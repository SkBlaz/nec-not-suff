from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import numpy as np

VARIANTS = [
    ("eval_only", "eval-only"),
    ("calib_eval", "cal.+eval"),
]


def _finite(xs):
    return [float(x) for x in xs if x is not None and math.isfinite(float(x))]


def _mean_std(xs):
    xs = _finite(xs)
    if not xs:
        return float("nan"), float("nan")
    arr = np.asarray(xs, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _seed_of(path: str) -> int:
    m = re.search(r"_seed(\d+)", path)
    return int(m.group(1)) if m else -1


def load_llama(root: str, variant: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, variant, "llama_seed*", "*_curve_seeds.json"))):
        d = json.load(open(path))
        for seed_rows in d.get("per_seed_records", []):
            for r in seed_rows:
                rows.append(dict(
                    model=d["model_name"], layer=int(d["layer"]), seed=int(r["seed"]),
                    N=int(r["uniform_N"]), S=int(r["total"]),
                    ppl_full=r["ppl_full"], ppl_prop=r["ppl_prop"], ppl_unif=r["ppl_unif"],
                    gap_close=r["gap_close"],
                    n_calibration_texts=d.get("n_calibration_texts"),
                    n_eval_texts=d.get("n_eval_texts"),
                ))
    return rows


def load_pythia(root: str, variant: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, variant, "pythia_seed*", "*_budget.json"))):
        d = json.load(open(path))
        seed = _seed_of(path)
        for r in d.get("records", []):
            rows.append(dict(
                model=d["model_name"], layer=int(d["layer"]), seed=seed,
                S=int(r["budget"]), ppl_full=r["ppl_full"], ppl_prop=r["ppl_prop"],
                ppl_unif=r["ppl_unif"], gap_close=r["gap_close_prop_vs_unif"],
                n_calibration_texts=d.get("n_calibration_texts"),
                n_eval_texts=d.get("n_eval_texts"),
            ))
    return rows


def summarize(rows: list[dict]) -> dict:
    ppl_full = _mean_std([r["ppl_full"] for r in rows])
    ppl_prop = _mean_std([r["ppl_prop"] for r in rows])
    ppl_unif = _mean_std([r["ppl_unif"] for r in rows])
    gaps = _finite([r["gap_close"] for r in rows])
    gap = _mean_std(gaps)
    deltas = [r["ppl_prop"] - r["ppl_unif"] for r in rows]
    return dict(
        n_cells=len(rows),
        seeds=sorted({r["seed"] for r in rows}),
        ppl_full_mean=ppl_full[0], ppl_full_std=ppl_full[1],
        ppl_prop_mean=ppl_prop[0], ppl_prop_std=ppl_prop[1],
        ppl_unif_mean=ppl_unif[0], ppl_unif_std=ppl_unif[1],
        delta_ppl_mean=_mean_std(deltas)[0],
        gap_close_mean=gap[0], gap_close_std=gap[1],
        n_positive=int(sum(g > 0 for g in gaps)), n_finite_gap=len(gaps),
        n_calibration_texts=sorted({r["n_calibration_texts"] for r in rows if r["n_calibration_texts"]}),
        n_eval_texts=sorted({r["n_eval_texts"] for r in rows if r["n_eval_texts"]}),
    )


def fmt_pm(m: float, s: float, digits: int = 2) -> str:
    if not math.isfinite(m):
        return "--"
    return f"${m:.{digits}f}\\!\\pm\\!{s:.{digits}f}$"


def fmt_pct_pm(m: float, s: float) -> str:
    if not math.isfinite(m):
        return "--"
    return f"${100 * m:+.1f}\\!\\pm\\!{100 * s:.1f}\\%$"


def fmt_signed(x: float) -> str:
    return "--" if not math.isfinite(x) else f"${x:+.2f}$"


def short_model(name: str) -> str:
    return name.split("/")[-1]


def build(root: str) -> dict:
    out: dict = dict(variants={})
    for key, _ in VARIANTS:
        llama = load_llama(root, key)
        pythia = load_pythia(root, key)
        v = dict(llama=[], pythia=[], pythia_cells=[])
        for (model, layer, N, S) in sorted({(r["model"], r["layer"], r["N"], r["S"]) for r in llama}):
            cell = [r for r in llama if (r["model"], r["layer"], r["N"], r["S"]) == (model, layer, N, S)]
            v["llama"].append(dict(model=model, layer=layer, N=N, S=S, **summarize(cell)))
        for (model, layer) in sorted({(r["model"], r["layer"]) for r in pythia}):
            cell = [r for r in pythia if (r["model"], r["layer"]) == (model, layer)]
            v["pythia"].append(dict(model=model, layer=layer,
                                    budgets=sorted({r["S"] for r in cell}), **summarize(cell)))
            for S in sorted({r["S"] for r in cell}):
                sub = [r for r in cell if r["S"] == S]
                v["pythia_cells"].append(dict(model=model, layer=layer, S=S, **summarize(sub)))
        out["variants"][key] = v
    return out


def write_table(summary: dict, out_tex: str) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"variant & cell & $S$ & seeds & PPL prop & PPL unif & $\Delta$PPL & gap-close & sign \\",
        r"\midrule",
    ]
    first = True
    for key, label in VARIANTS:
        v = summary["variants"].get(key, {})
        rows = v.get("llama", []) + v.get("pythia", [])
        if not rows:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        for r in v.get("llama", []):
            lines.append(
                f"{label} & {short_model(r['model'])} L{r['layer']} & ${r['S']}$ & ${len(r['seeds'])}$ & "
                f"{fmt_pm(r['ppl_prop_mean'], r['ppl_prop_std'])} & {fmt_pm(r['ppl_unif_mean'], r['ppl_unif_std'])} & "
                f"{fmt_signed(r['delta_ppl_mean'])} & {fmt_pct_pm(r['gap_close_mean'], r['gap_close_std'])} & "
                f"${r['n_positive']}/{r['n_finite_gap']}$ \\\\"
            )
        for r in v.get("pythia", []):
            budgets = r["budgets"]
            s_label = f"${budgets[0]}$--${budgets[-1]}$" if len(budgets) > 1 else f"${budgets[0]}$"
            lines.append(
                f"{label} & {short_model(r['model'])} L{r['layer']} & {s_label} & ${len(r['seeds'])}$ & "
                f"{fmt_pm(r['ppl_prop_mean'], r['ppl_prop_std'])} & {fmt_pm(r['ppl_unif_mean'], r['ppl_unif_std'])} & "
                f"{fmt_signed(r['delta_ppl_mean'])} & {fmt_pct_pm(r['gap_close_mean'], r['gap_close_std'])} & "
                f"${r['n_positive']}/{r['n_finite_gap']}$ \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out_tex) or ".", exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/p1_heldout_large")
    p.add_argument("--stats", default="data/heldout/p1_large_stats.json")
    p.add_argument("--out_json", default="results/p1_heldout_large/summary.json")
    p.add_argument("--out_tex", default="../../paper/tables/p1_heldout_large.tex")
    args = p.parse_args()

    summary = build(args.root)
    if os.path.exists(args.stats):
        summary["data"] = json.load(open(args.stats))
    n_rows = sum(len(v["llama"]) + len(v["pythia"]) for v in summary["variants"].values())
    if n_rows == 0:
        raise SystemExit(f"no larger-held-out-evaluation records under {args.root}")
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=True)
    write_table(summary, args.out_tex)
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tex} ({n_rows} rows)")


if __name__ == "__main__":
    main()
