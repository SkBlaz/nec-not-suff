from __future__ import annotations

import csv
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np


def finite(x: Any) -> bool:
    try:
        return np.isfinite(float(x))
    except Exception:
        return False


def j_threshold(spec: list[float], threshold: float = 0.1) -> int:
    arr = np.asarray(spec, dtype=float)
    sigma1 = max(float(arr[0]), 1e-12)
    mask = (arr / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(arr.size)


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def synthetic_coherence_rows(root: str) -> list[dict[str, Any]]:
    rows = []
    for r in read_csv(os.path.join(root, "results/e15_coh.csv")):
        if not finite(r.get("ratio")) or not finite(r.get("coherence_median")):
            continue
        pred = float(r["predicted_lower_bound"])
        if pred <= 1e-6:
            continue
        coh = float(r["coherence_median"])
        ratio = float(r["ratio"])
        rows.append(dict(
            source="synthetic coherence",
            regime="coherent" if coh >= 1e-3 else "low coherence",
            ratio=ratio,
            success=ratio <= 3.0,
        ))
    return rows


def lm_spectrum_index(root: str) -> dict[tuple[str, int, int, int], int]:
    index: dict[tuple[str, int, int, int], int] = {}
    for path in glob.glob(os.path.join(root, "results/e3_lm/*.json")):
        data = json.load(open(path))
        for r in data.get("records", []):
            key = (r["model"], int(r["layer"]), int(r["head"]), int(r["prompt_idx"]))
            index[key] = j_threshold(r["spectrum"])
    tasks = os.path.join(root, "results/lm_train_tasks.json")
    if os.path.exists(tasks):
        for t in json.load(open(tasks)):
            key = (t["model_name"], int(t["layer"]), int(t["head"]), int(t["prompt_idx"]))
            index[key] = int(t["j_10pct"])
    return index


def parse_lm_train_filename(path: str) -> tuple[str, int, int, int] | None:
    name = Path(path).stem
    m = re.search(r"(.+)_L(\d+)_H(\d+)_p(\d+)_N\d+", name)
    if not m:
        return None
    return (m.group(1).replace("_", "/"), int(m.group(2)), int(m.group(3)), int(m.group(4)))


def lm_train_rows(root: str) -> list[dict[str, Any]]:
    index = lm_spectrum_index(root)
    rows = []
    for path in glob.glob(os.path.join(root, "results/lm_train/*.json")):
        d = json.load(open(path))
        key = (
            d.get("model_name"),
            int(d.get("layer", -1)),
            int(d.get("head", -1)),
            int(d.get("prompt_idx", -1)),
        )
        if key[0] is None:
            parsed = parse_lm_train_filename(path)
            if parsed is None:
                continue
            key = parsed
        j = index.get(key)
        if j is None or not finite(d.get("ratio")):
            continue
        N = int(d["N"])
        rows.append(dict(
            source="LM-head distillation",
            regime="rank feasible" if N >= j - 1 else "under budget",
            ratio=float(d["ratio"]),
            success=float(d["ratio"]) <= 3.0,
        ))
    return rows


def p1_rows(root: str) -> list[dict[str, Any]]:
    rows = []
    path = os.path.join(root, "results/p1_predict_verify/p1_full.csv")
    if not os.path.exists(path):
        return rows
    for r in read_csv(path):
        if not finite(r.get("ppl_unif")) or not finite(r.get("ppl_prop")):
            continue
        spread = int(float(r["spread"]))
        budget = r.get("budget", "")
        tight = budget not in ("", "nan") and float(budget) <= 2
        if spread >= 3 and tight:
            regime = "heavy-tail tight budget"
        elif spread <= 1:
            regime = "homogeneous ranks"
        else:
            regime = "intermediate allocation"
        rows.append(dict(
            source="single-layer PPL allocation",
            regime=regime,
            delta=float(r["ppl_unif"]) - float(r["ppl_prop"]),
            success=(float(r["ppl_unif"]) - float(r["ppl_prop"])) > 0.0,
        ))
    return rows


def prereg_rows(root: str) -> list[dict[str, Any]]:
    path = os.path.join(root, "results/p1_preregister/summary.json")
    if not os.path.exists(path):
        return []
    data = json.load(open(path))
    rows = []
    for r in data.get("rows", []):
        if (r.get("status") != "completed" or not r.get("budget_matched", True)
                or not finite(r.get("delta_ppl"))):
            continue
        rows.append(dict(
            source="prospective held-out PPL",
            regime=r.get("group", "unknown"),
            delta=float(r["delta_ppl"]),
            success=float(r["delta_ppl"]) > 0.0,
        ))
    return rows


def summarize_ratio(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for source in sorted({r["source"] for r in rows}):
        for regime in sorted({r["regime"] for r in rows if r["source"] == source}):
            vals = [r for r in rows if r["source"] == source and r["regime"] == regime]
            ratios = np.asarray([v["ratio"] for v in vals], dtype=float)
            out.append(dict(
                source=source,
                regime=regime,
                n=int(len(vals)),
                metric=f"median ratio {float(np.median(ratios)):.2g}",
                success=f"{100*np.mean([v['success'] for v in vals]):.0f}\\%",
            ))
    return out


def summarize_gap(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for source in sorted({r["source"] for r in rows}):
        for regime in sorted({r["regime"] for r in rows if r["source"] == source}):
            vals = [r for r in rows if r["source"] == source and r["regime"] == regime]
            deltas = np.asarray([v["delta"] for v in vals], dtype=float)
            out.append(dict(
                source=source,
                regime=regime.replace("_", " "),
                n=int(len(vals)),
                metric=f"mean PPL gain {float(np.mean(deltas)):+.2f}",
                success=f"{100*np.mean([v['success'] for v in vals]):.0f}\\%",
            ))
    return out


def write_table(rows: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"evidence source & diagnostic regime & $n$ & observed outcome \\",
        r"\midrule",
    ]
    for r in rows:
        source = r["source"].replace("_", r"\_")
        regime = r["regime"].replace("_", r"\_")
        lines.append(f"{source} & {regime} & {r['n']} & {r['metric']} / success {r['success']} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    root = "."
    ratio_rows = synthetic_coherence_rows(root) + lm_train_rows(root)
    gap_rows = p1_rows(root) + prereg_rows(root)
    summary_rows = summarize_ratio(ratio_rows) + summarize_gap(gap_rows)
    out = dict(rows=summary_rows)
    os.makedirs("results", exist_ok=True)
    with open("results/diagnostic_rule_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    write_table(summary_rows, "tables/diagnostic_rule_summary.tex")
    if os.path.isdir("../../paper/tables"):
        write_table(summary_rows, "../../paper/tables/diagnostic_rule_summary.tex")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
