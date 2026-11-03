from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import numpy as np


def j_threshold(spectrum: list[float], threshold: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    below = np.flatnonzero(s / sigma1 <= threshold)
    return int(below[0] + 1) if below.size else int(s.size)


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x)
    ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def nice_model(name: str) -> str:
    return (name.replace("Qwen/", "")
            .replace("mistralai/", "")
            .replace("-v0.1", ""))


def load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            if path.endswith("summary.json"):
                continue
            data = json.load(open(path))
            for r in data.get("records", []):
                if "entropy_norm" not in r:
                    continue
                rr = dict(r)
                rr["model"] = data.get("model", rr.get("model", "unknown"))
                rr["j01"] = j_threshold(rr["spectrum"], 0.1)
                rows.append(rr)
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for model in sorted({r["model"] for r in rows}):
        vals = [r for r in rows if r["model"] == model]
        js = np.asarray([r["j01"] for r in vals], dtype=float)
        ent = np.asarray([r["entropy_norm"] for r in vals], dtype=float)
        out.append(dict(
            model=model,
            n=len(vals),
            median_j01=float(np.median(js)),
            p95_j01=float(np.percentile(js, 95, method="inverted_cdf")),
            median_entropy=float(np.median(ent)),
            rho_entropy_j01=spearman(ent, js),
        ))
    return out


def write_table(summary: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & $n$ & p95 $\widehat j_{0.1}$ & median entropy & Spearman $\rho$ \\",
        r"\midrule",
    ]
    for r in summary:
        lines.append(
            f"{nice_model(r['model'])} & {r['n']} & {r['p95_j01']:.0f} & "
            f"{r['median_entropy']:.2f} & {r['rho_entropy_j01']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--patterns", nargs="+", default=["results/nonllama_7b_attention/*.json"])
    p.add_argument("--out_json", default="results/real_entropy_audit.json")
    p.add_argument("--out_tex", default="tables/real_entropy_audit.tex")
    args = p.parse_args()
    rows = load_records(args.patterns)
    summary = summarize(rows)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"summary": summary, "n_records": len(rows)}, f, indent=2)
    write_table(summary, args.out_tex)
    root = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root)):
        write_table(summary, root)
    print(json.dumps({"summary": summary, "n_records": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
