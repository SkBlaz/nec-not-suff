from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import paper_style
from paper_style import N_COLORS_4
from model_names import pretty_model


paper_style.apply_style()


def j_threshold(spectrum: list[float], threshold: float) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    mask = (s / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            records = data.get("records", [])
            if not records:
                continue
            model = data.get("model") or records[0].get("model", "unknown")
            if "full_grid_zamba2" in path:
                grid_kind = "all attention blocks"
                expected = len(data.get("hybrid_layers", [])) * len({r["head"] for r in records}) * len({r["prompt_idx"] for r in records})
            else:
                grid_kind = "all layers"
                expected = int(data.get("expected_records", len(records)))
            for r in records:
                rr = dict(r)
                rr["source_path"] = path
                rr["model"] = model
                rr["grid_kind"] = grid_kind
                rr["expected_records"] = expected
                rows.append(rr)
    return rows


def nice_model(name: str) -> str:
    return pretty_model(name)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for model in sorted({r["model"] for r in rows}):
        vals = [r for r in rows if r["model"] == model]
        js01 = np.asarray([j_threshold(v["spectrum"], 0.1) for v in vals])
        js005 = np.asarray([j_threshold(v["spectrum"], 0.05) for v in vals])
        js001 = np.asarray([j_threshold(v["spectrum"], 0.01) for v in vals])
        layers = sorted({int(v["layer"]) for v in vals})
        heads = sorted({int(v["head"]) for v in vals})
        prompts = sorted({int(v["prompt_idx"]) for v in vals})
        out.append(dict(
            model=model,
            grid_kind=vals[0]["grid_kind"],
            n=len(vals),
            expected_records=int(vals[0].get("expected_records", len(vals))),
            complete_grid=(len(vals) == int(vals[0].get("expected_records", len(vals)))),
            n_layers_or_blocks=len(layers),
            n_heads=len(heads),
            n_prompts=len(prompts),
            median_j01=float(np.median(js01)),
            p90_j01=float(np.percentile(js01, 90)),
            p95_j01=float(np.percentile(js01, 95, method="inverted_cdf")),
            max_j01=int(np.max(js01)),
            pct_j01_le8=float(np.mean(js01 <= 8) * 100),
            pct_j01_le16=float(np.mean(js01 <= 16) * 100),
            median_j005=float(np.median(js005)),
            pct_j005_le16=float(np.mean(js005 <= 16) * 100),
            median_j001=float(np.median(js001)),
            pct_j001_le16=float(np.mean(js001 <= 16) * 100),
            median_coh=float(np.nanmedian([v.get("coherence_median", np.nan) for v in vals])),
        ))
    return out


def write_summary_table(summary: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & $n$ & layers/blocks & heads & prompts & p95 $j_{0.1}$ & $\Pr(j_{0.1}\le8)$ \\",
        r"\midrule",
    ]
    for r in summary:
        lines.append(
            f"{nice_model(r['model'])} & {r['n']} & "
            f"{r['n_layers_or_blocks']} & {r['n_heads']} & {r['n_prompts']} & "
            f"{r['p95_j01']:.0f} & "
            f"{r['pct_j01_le8']:.1f}\\% \\\\"
        )
    total_n = sum(int(r["n"]) for r in summary)
    total_pct = sum(float(r["pct_j01_le8"]) * int(r["n"]) for r in summary) / max(total_n, 1)
    lines.extend([
        r"\midrule",
        f"Full-grid core total & {total_n} & -- & -- & -- & -- & {total_pct:.1f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_threshold_table(summary: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & med. $j_{0.1}$ & $\Pr(j_{0.1}\le8)$ & med. $j_{0.05}$ & $\Pr(j_{0.05}\le16)$ & med. $j_{0.01}$ & $\Pr(j_{0.01}\le16)$ \\",
        r"\midrule",
    ]
    for r in summary:
        lines.append(
            f"{nice_model(r['model'])} & {r['median_j01']:.0f} & {r['pct_j01_le8']:.1f}\\% & "
            f"{r['median_j005']:.0f} & {r['pct_j005_le16']:.1f}\\% & "
            f"{r['median_j001']:.0f} & {r['pct_j001_le16']:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def wilson_interval_pct(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half_width = z * np.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    lo = max(0.0, center - half_width)
    hi = min(1.0, center + half_width)
    return (100.0 * lo, 100.0 * hi)


def proportion_summary(flags: list[bool]) -> tuple[float, tuple[float, float]]:
    n = len(flags)
    successes = int(np.sum(flags))
    pct = 100.0 * successes / max(n, 1)
    lo, hi = wilson_interval_pct(successes, n)
    return pct, (pct - lo, hi - pct)


def write_figure(rows: list[dict[str, Any]], out_pdf: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    models = sorted({r["model"] for r in rows})
    colors = N_COLORS_4
    for idx, model in enumerate(models):
        vals = np.asarray([j_threshold(r["spectrum"], 0.1) for r in rows if r["model"] == model], dtype=float)
        xs = np.sort(vals)
        ys = np.arange(1, xs.size + 1) / max(xs.size, 1)
        axes[0].step(xs, ys, where="post", lw=1.5,
                     color=colors[idx % len(colors)], label=nice_model(model))
    axes[0].axvline(8, color="black", linestyle=":", lw=1)
    axes[0].set_xlabel(r"$j_{0.1}$")
    axes[0].set_ylabel("empirical CDF")
    axes[0].set_xlim(0.5, 22.5)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=6)
    axes[0].set_title("Full-grid CDF")

    xs = np.arange(len(models))
    pct01 = []
    pct005 = []
    pct001 = []
    err01 = []
    err005 = []
    err001 = []
    for model in models:
        vals = [r for r in rows if r["model"] == model]
        pct, err = proportion_summary([j_threshold(v["spectrum"], 0.1) <= 8 for v in vals])
        pct01.append(pct)
        err01.append(err)
        pct, err = proportion_summary([j_threshold(v["spectrum"], 0.05) <= 16 for v in vals])
        pct005.append(pct)
        err005.append(err)
        pct, err = proportion_summary([j_threshold(v["spectrum"], 0.01) <= 16 for v in vals])
        pct001.append(pct)
        err001.append(err)
    width = 0.25
    error_kw = dict(ecolor="black", elinewidth=0.8, capsize=2, capthick=0.8)
    axes[1].bar(xs - width, pct01, width, yerr=np.asarray(err01).T,
                label=r"$j_{0.1}\leq 8$", color=colors[0], error_kw=error_kw)
    axes[1].bar(xs, pct005, width, yerr=np.asarray(err005).T,
                label=r"$j_{0.05}\leq 16$", color=colors[1], error_kw=error_kw)
    axes[1].bar(xs + width, pct001, width, yerr=np.asarray(err001).T,
                label=r"$j_{0.01}\leq 16$", color=colors[2], error_kw=error_kw)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([nice_model(m).replace("Llama-", "L-") for m in models], rotation=30, ha="right", fontsize=6)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("records (%)")
    axes[1].legend(fontsize=6)
    axes[1].set_title("Threshold sensitivity")
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--patterns", nargs="+", default=[
        "results/full_grid_attention/*.json",
        "results/full_grid_zamba2/*.json",
    ])
    p.add_argument("--out_json", default="results/full_grid_attention_summary.json")
    p.add_argument("--summary_tex", default="tables/full_grid_modern_summary.tex")
    p.add_argument("--threshold_tex", default="tables/full_grid_threshold_sensitivity.tex")
    p.add_argument("--figure", default="figures/full_grid_modern_distributions.pdf")
    args = p.parse_args()

    rows = load_records(args.patterns)
    summary = summarize(rows)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(dict(summary=summary, n_records=len(rows)), f, indent=2)
    write_summary_table(summary, args.summary_tex)
    write_threshold_table(summary, args.threshold_tex)
    write_figure(rows, args.figure)
    for path in [args.summary_tex, args.threshold_tex]:
        root = os.path.join("..", "tables", os.path.basename(path))
        if os.path.isdir(os.path.dirname(root)):
            if path == args.summary_tex:
                write_summary_table(summary, root)
            else:
                write_threshold_table(summary, root)
    root_fig = os.path.join("..", "figures", os.path.basename(args.figure))
    if os.path.isdir(os.path.dirname(root_fig)):
        write_figure(rows, root_fig)
    print(json.dumps(dict(n_records=len(rows), summary=summary), indent=2))


if __name__ == "__main__":
    main()
