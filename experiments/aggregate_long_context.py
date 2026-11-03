from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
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


def load_runs(pattern: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    model_summaries: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        data = json.load(open(path))
        records.extend(data.get("records", []))
        failures.extend(data.get("failures", []))
        model_summaries.append(dict(
            path=path,
            model=data.get("model"),
            n_layer=data.get("n_layer"),
            n_head=data.get("n_head"),
            n_prompts=data.get("n_prompts"),
            n_records=len(data.get("records", [])),
            expected_records=data.get("expected_records"),
            complete_layer_head_prompt_grid=data.get("complete_layer_head_prompt_grid"),
            n_failures=len(data.get("failures", [])),
        ))
    return records, failures, model_summaries


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["model"], r["task"], int(r["target_T"]))].append(r)
    rows: list[dict[str, Any]] = []
    for (model, task, target_T), vals in sorted(groups.items()):
        js01 = np.asarray([j_threshold(v["spectrum"], 0.1) for v in vals])
        js005 = np.asarray([j_threshold(v["spectrum"], 0.05) for v in vals])
        js001 = np.asarray([j_threshold(v["spectrum"], 0.01) for v in vals])
        rows.append(dict(
            model=model,
            task=task,
            target_T=target_T,
            n=len(vals),
            n_prompts=len({v["prompt_id"] for v in vals}),
            n_layers=len({int(v["layer"]) for v in vals}),
            n_heads=len({int(v["head"]) for v in vals}),
            median_j01=float(np.median(js01)),
            p95_j01=float(np.percentile(js01, 95, method="inverted_cdf")),
            pct_j01_le8=float(np.mean(js01 <= 8) * 100),
            pct_j01_le16=float(np.mean(js01 <= 16) * 100),
            median_j005=float(np.median(js005)),
            p95_j005=float(np.percentile(js005, 95, method="inverted_cdf")),
            pct_j005_le16=float(np.mean(js005 <= 16) * 100),
            median_j001=float(np.median(js001)),
            p95_j001=float(np.percentile(js001, 95, method="inverted_cdf")),
            pct_j001_le16=float(np.mean(js001 <= 16) * 100),
            median_coh=float(np.nanmedian([v.get("coherence_median", np.nan) for v in vals])),
        ))
    return rows


def write_csv(rows: list[dict[str, Any]], out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    if not rows:
        return
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def nice_model(name: str) -> str:
    return pretty_model(name)


def write_table(rows: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    def fmt_j(x: float) -> str:
        return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Model & task & $T$ & $n$ & med. $j_{0.1}$ & p95 $j_{0.1}$ & $\Pr(j_{0.1}\le8)$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{nice_model(r['model'])} & {r['task']} & {r['target_T']} & {r['n']} & "
            f"{fmt_j(r['median_j01'])} & {r['p95_j01']:.0f} & {r['pct_j01_le8']:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_coverage(plan: dict[str, Any], model_summaries: list[dict[str, Any]],
                   failures: list[dict[str, Any]], out_json: str) -> dict[str, Any]:
    expected_models = set(plan["models"])
    seen_models = {m["model"] for m in model_summaries}
    missing_models = sorted(expected_models - seen_models)
    extra_models = sorted(seen_models - expected_models)
    complete = all(m.get("complete_layer_head_prompt_grid") for m in model_summaries)
    cov = dict(
        protocol=plan["protocol"],
        expected_models=sorted(expected_models),
        completed_models=sorted(seen_models),
        missing_models=missing_models,
        extra_models=extra_models,
        expected_prompt_cells=plan["expected_prompt_cells"],
        model_summaries=model_summaries,
        failures=failures,
        complete_declared_frame=(not missing_models and not extra_models and complete and not failures),
    )
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(cov, f, indent=2)
    return cov


def write_figure(rows: list[dict[str, Any]], out_pdf: str) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    if not rows:
        return
    models = sorted({r["model"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.0), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        subset = [r for r in rows if r["model"] == model]
        for idx, task in enumerate(tasks):
            vals = sorted([r for r in subset if r["task"] == task], key=lambda r: r["target_T"])
            if not vals:
                continue
            ax.plot([r["target_T"] for r in vals], [r["p95_j01"] for r in vals],
                    marker="o", color=N_COLORS_4[idx % len(N_COLORS_4)], label=task)
        ax.axhline(8, color="black", linestyle=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("context length T")
        ax.set_title(nice_model(model))
    axes[0].set_ylabel(r"p95 $j_{0.1}$")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="results/long_context/plan.json")
    p.add_argument("--runs", default="results/long_context/runs/*.json")
    p.add_argument("--out_json", default="results/long_context/summary.json")
    p.add_argument("--out_csv", default="results/long_context/summary.csv")
    p.add_argument("--coverage_json", default="results/long_context/coverage.json")
    p.add_argument("--failures_json", default="results/long_context/failures.json")
    p.add_argument("--out_tex", default="tables/long_context_summary.tex")
    p.add_argument("--figure", default="figures/long_context_length_scaling.pdf")
    args = p.parse_args()

    plan = json.load(open(args.plan))
    records, failures, model_summaries = load_runs(args.runs)
    expected_models = set(plan["models"])
    expected_prompt_ids = {p["prompt_id"] for p in plan["prompt_specs"]}
    records = [
        r for r in records
        if r.get("model") in expected_models and r.get("prompt_id") in expected_prompt_ids
    ]
    rows = summarize(records)
    coverage = write_coverage(plan, model_summaries, failures, args.coverage_json)
    os.makedirs(os.path.dirname(args.failures_json), exist_ok=True)
    with open(args.failures_json, "w") as f:
        json.dump(dict(failures=failures), f, indent=2)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(dict(summary=rows, coverage=coverage, n_records=len(records)), f, indent=2)
    write_csv(rows, args.out_csv)
    write_table(rows, args.out_tex)
    write_figure(rows, args.figure)
    root_table = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root_table)):
        write_table(rows, root_table)
    root_fig = os.path.join("..", "figures", os.path.basename(args.figure))
    if os.path.isdir(os.path.dirname(root_fig)):
        write_figure(rows, root_fig)
    print(json.dumps(dict(n_records=len(records), complete=coverage["complete_declared_frame"], rows=rows), indent=2))


if __name__ == "__main__":
    main()
