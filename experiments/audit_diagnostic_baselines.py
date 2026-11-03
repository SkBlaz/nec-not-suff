from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from spectrum import build_target, split_coherence


def j_operator(spectrum: np.ndarray, tau: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    below = np.flatnonzero(s / sigma1 <= tau)
    return int(below[0] + 1) if below.size else int(s.size + 1)


def j_frobenius_tail(spectrum: np.ndarray, tau: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    total = max(float(np.sqrt(np.sum(s * s))), 1e-12)
    for r in range(s.size):
        tail = float(np.sqrt(np.sum(s[r:] * s[r:])))
        if tail <= tau * total:
            return int(r + 1)
    return int(s.size + 1)


def split_spectra(A: np.ndarray, n_splits: int = 64) -> list[np.ndarray]:
    T = A.shape[0]
    splits = np.unique(np.linspace(max(1, T // 16), T - 2, n_splits, dtype=int))
    out: list[np.ndarray] = []
    for m in splits:
        block = A[m + 1:, :m + 1]
        if min(block.shape) > 0:
            out.append(np.linalg.svd(block, compute_uv=False))
    return out


def normalized_attention_entropy(A: np.ndarray) -> float:
    vals = []
    for t in range(A.shape[0]):
        row = np.asarray(A[t, :t + 1], dtype=float)
        row = row[row > 0]
        if row.size <= 1:
            continue
        entropy = -float(np.sum(row * np.log(np.maximum(row, 1e-30))))
        vals.append(entropy / np.log(t + 1))
    return float(np.mean(vals)) if vals else float("nan")


def summarize_target(name: str, family: str, kwargs: dict[str, Any],
                     seeds: range = range(3), tau: float = 0.1) -> dict[str, Any]:
    rows = []
    for seed in seeds:
        _, _, A = build_target(family, seed=seed, **kwargs)
        spectra = split_spectra(A)
        n_top = max(len(s) for s in spectra)
        max_split = np.zeros(n_top)
        median_split_js = []
        median_frob_js = []
        for s in spectra:
            max_split[:len(s)] = np.maximum(max_split[:len(s)], s)
            median_split_js.append(j_operator(s, tau))
            median_frob_js.append(j_frobenius_tail(s, tau))
        coh = split_coherence(A, k=8, n_splits=32)
        rows.append(dict(
            max_split_j=j_operator(max_split, tau),
            median_split_j=float(np.median(median_split_js)),
            median_frobenius_tail_j=float(np.median(median_frob_js)),
            entropy_norm=normalized_attention_entropy(A),
            coherence_median=float(coh["median_principal_cos"]),
            operator_overlap_max=float(coh["max_operator_overlap"]),
            operator_overlap_median=float(coh["median_operator_overlap"]),
        ))
    return dict(
        target=name,
        n=len(rows),
        max_split_j=float(np.median([r["max_split_j"] for r in rows])),
        median_split_j=float(np.median([r["median_split_j"] for r in rows])),
        median_frobenius_tail_j=float(np.median([r["median_frobenius_tail_j"] for r in rows])),
        entropy_norm=float(np.median([r["entropy_norm"] for r in rows])),
        coherence_median=float(np.median([r["coherence_median"] for r in rows])),
        operator_overlap_max=float(np.median([r["operator_overlap_max"] for r in rows])),
        operator_overlap_median=float(np.median([r["operator_overlap_median"] for r in rows])),
    )


def fmt(x: float) -> str:
    if not np.isfinite(x):
        return "--"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.1f}"


def write_table(rows: list[dict[str, Any]], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"target & max split $j$ & med. split $j$ & med. Frob. $j$ & entropy & med. coh & med. $\nu$ \\",
        r"\midrule",
    ]
    for r in rows:
        name = r"\texttt{" + r["target"].replace("_", r"\_") + "}"
        lines.append(
            f"{name} & {fmt(r['max_split_j'])} & {fmt(r['median_split_j'])} & "
            f"{fmt(r['median_frobenius_tail_j'])} & {r['entropy_norm']:.2f} & "
            f"{r['coherence_median']:.1e} & {r['operator_overlap_median']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    specs = [
        ("retrieval_clean", "retrieval_clean", dict(T=128, K_mem=64, d=64, R=4.0)),
        ("retrieval", "retrieval", dict(T=512, K_mem=64, d=8, R=4.0)),
        ("smooth", "smooth", dict(T=512, K_mem=64, d=8, R=4.0)),
        ("clustered", "clustered", dict(T=512, K_mem=64, d=8, R=4.0)),
        ("interp", "alpha", dict(T=512, K_mem=64, d=8, R=4.0, alpha=0.5)),
    ]
    rows = [summarize_target(*spec) for spec in specs]
    os.makedirs("results", exist_ok=True)
    with open("results/diagnostic_baselines.json", "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    write_table(rows, "../../paper/tables/diagnostic_baselines.tex")
    print(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
