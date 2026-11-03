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


def nice_model(name: str) -> str:
    return (name.replace("Qwen/", "")
            .replace("mistralai/", "")
            .replace("-v0.1", ""))


def load(path: str) -> dict[str, Any]:
    data = json.load(open(path))
    records = data.get("records", [])
    js = np.asarray([j_threshold(r["spectrum"], 0.1) for r in records], dtype=float)
    Ts = sorted({int(r.get("T", 0)) for r in records})
    entropy = [float(r["entropy_norm"]) for r in records if np.isfinite(r.get("entropy_norm", np.nan))]
    return dict(
        model=data.get("model") or records[0].get("model", "unknown"),
        max_T=max(Ts) if Ts else 0,
        n=len(records),
        n_layer=int(data.get("n_layer", len({r["layer"] for r in records}))),
        n_head=int(data.get("n_head", len({r["head"] for r in records}))),
        n_prompts=int(data.get("n_prompts", len({r["prompt_idx"] for r in records}))),
        complete=bool(data.get("complete_layer_head_prompt_grid", False)),
        median_j01=float(np.median(js)),
        p95_j01=float(np.percentile(js, 95, method="inverted_cdf")),
        max_j01=int(np.max(js)),
        pct_j01_le8=float(np.mean(js <= 8) * 100),
        median_entropy=float(np.median(entropy)) if entropy else float("nan"),
    )


def write_table(rows: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Model & max $T$ & $n$ & layers & heads & prompts & p95 $\widehat j_{0.1}$ & $\Pr(\widehat j_{0.1}\le8)$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{nice_model(r['model'])} & {r['max_T']} & {r['n']} & {r['n_layer']} & "
            f"{r['n_head']} & {r['n_prompts']} & {r['p95_j01']:.0f} & "
            f"{r['pct_j01_le8']:.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--patterns", nargs="+", default=["results/nonllama_7b_attention/*.json"])
    p.add_argument("--out_json", default="results/nonllama_7b_attention/summary.json")
    p.add_argument("--out_tex", default="tables/nonllama_7b_summary.tex")
    args = p.parse_args()

    paths = []
    for pattern in args.patterns:
        paths.extend(glob.glob(pattern))
    rows = [load(path) for path in sorted(paths) if not path.endswith("summary.json")]
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    write_table(rows, args.out_tex)
    root = os.path.join("..", "tables", os.path.basename(args.out_tex))
    if os.path.isdir(os.path.dirname(root)):
        write_table(rows, root)
    print(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
