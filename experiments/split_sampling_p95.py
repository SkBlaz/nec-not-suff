from __future__ import annotations

import argparse
import json
import os

import numpy as np

SPLITS = (8, 12, 16)
PANELS = {
    "combined": {
        "inputs": ["results/split_sampling_validation.json",
                   "results/split_sampling_headline_T192.json"],
        "out_tex": "../../paper/tables/split_sampling_combined_p95.tex",
    },
    "scale_8b": {
        "inputs": ["results/long_context_scale_8b/split_sampling_audit.json"],
        "out_tex": "../../paper/tables/long_context_scale_8b_split_sampling_p95.tex",
    },
}


def p95(x, method: str = "linear") -> float:
    return float(np.percentile(np.asarray(x, dtype=float), 95, method=method))


def summarize(rows: list[dict]) -> dict:
    exact = np.array([int(r["exact_j01"]) for r in rows])
    out = {"n": len(rows),
           "exact": {"p95_j01": p95(exact), "p95_j01_nearest_rank": p95(exact, "inverted_cdf"),
                     "median_j01": float(np.median(exact))},
           "by_split": {}}
    for s in SPLITS:
        samp = np.array([int(r[f"j01_s{s}"]) for r in rows])
        err = np.abs(samp - exact)
        rel = [float(r[f"rel_linf_s{s}"]) for r in rows]
        out["by_split"][str(s)] = {
            "exact_match": float(np.mean(err == 0)),
            "within_one": float(np.mean(err <= 1)),
            "max_abs_j_error": int(err.max()),
            "median_rel_linf": float(np.median(rel)),
            "p95_j01": p95(samp),
            "p95_j01_nearest_rank": p95(samp, "inverted_cdf"),
            "median_j01": float(np.median(samp)),
            "mean_signed_j_error": float(np.mean(samp - exact)),
        }
    return out


def fmt_p(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


def write_table(summary: dict, out_tex: str) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"sampled splits & $n$ & exact $j_{0.1}$ match & within $\pm1$ & max $|{\Delta}j|$ & median rel. spectrum error & p95 $j_{0.1}$ \\",
        r"\midrule",
        f"exact (all splits) & {summary['n']} & -- & -- & -- & -- & {fmt_p(summary['exact']['p95_j01_nearest_rank'])} \\\\",
    ]
    for s in SPLITS:
        b = summary["by_split"][str(s)]
        lines.append(
            f"{s} & {summary['n']} & {100*b['exact_match']:.1f}\\% & "
            f"{100*b['within_one']:.1f}\\% & {b['max_abs_j_error']} & "
            f"{100*b['median_rel_linf']:.2f}\\% & {fmt_p(b['p95_j01_nearest_rank'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description='Exact-vs-split-sampled p95 of j_0.1 on the split-sampling audits.')
    p.add_argument("--out_json", default="results/split_sampling_p95.json")
    args = p.parse_args()

    result = {"percentile": "table uses nearest-rank (inverted_cdf); linear interpolation also stored"}
    for name, cfg in PANELS.items():
        rows = []
        for path in cfg["inputs"]:
            rows.extend(json.load(open(path))["rows"])
        summary = summarize(rows)
        result[name] = summary
        write_table(summary, cfg["out_tex"])
        per = ", ".join(f"s{s}={fmt_p(summary['by_split'][str(s)]['p95_j01_nearest_rank'])}" for s in SPLITS)
        print(f"{name}: n={summary['n']} exact p95={fmt_p(summary['exact']['p95_j01_nearest_rank'])}; "
              f"sampled {per} (nearest-rank)")
        print(f"wrote {cfg['out_tex']}")
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
