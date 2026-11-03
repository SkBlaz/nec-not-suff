from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

TAUS = (0.1, 0.05, 0.01)
BUDGETS = (4, 8, 16, 32)
TABLE_CELLS = ((0.1, 16), (0.01, 8), (0.01, 16))
MODEL_ORDER = ("EleutherAI/pythia-1.4b", "allenai/OLMo-1B-hf",
               "unsloth/Llama-3.2-1B", "Zyphra/Zamba2-1.2B")
DISPLAY = {"EleutherAI/pythia-1.4b": "Pythia-1.4B", "allenai/OLMo-1B-hf": "OLMo-1B",
           "unsloth/Llama-3.2-1B": "Llama-3.2-1B", "Zyphra/Zamba2-1.2B": "Zamba2-1.2B"}


def j_threshold(spectrum, tau: float) -> int:
    s = np.asarray(spectrum, dtype=float)
    mask = (s / max(float(s[0]), 1e-12)) <= tau
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def load_records(patterns: list[str]) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            for r in data.get("records", []):
                model = data.get("model") or r.get("model")
                by_model[model].append(r)
    return by_model


def pct(mask) -> float:
    return float(100.0 * np.mean(mask))


def summarize(records: list[dict]) -> dict:
    out: dict = {"n_records": len(records)}
    heads = sorted({(int(r["layer"]), int(r["head"])) for r in records})
    out["n_heads"] = len(heads)
    for tau in TAUS:
        j = np.array([j_threshold(r["spectrum"], tau) for r in records])
        per_head: dict[tuple[int, int], list[int]] = defaultdict(list)
        for r, jj in zip(records, j):
            per_head[(int(r["layer"]), int(r["head"]))].append(int(jj))
        p95_head = np.array([np.percentile(per_head[h], 95, method="inverted_cdf") for h in heads])
        cell = {"median_j": float(np.median(j)), "p95_j": float(np.percentile(j, 95, method="inverted_cdf"))}
        for N in BUDGETS:
            cell[f"N{N}"] = {
                "reject_records_exact": pct(j > N + 1),
                "pct_records_j_gt_N": pct(j > N),
                "reject_heads_p95_exact": pct(p95_head > N + 1),
            }
        out[f"tau{tau}"] = cell
    return out


def high_rank_subset(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    recs = json.load(open(path)).get("recomputed_attention", {}).get("records", [])
    out = {}
    for label in sorted({r["label"] for r in recs}):
        sub = [r for r in recs if r["label"] == label]
        out[label] = {"model": sub[0]["model"], "n": len(sub),
                      "median_j01": float(np.median([r["j01"] for r in sub]))}
    return out


def write_table(summary: dict, out_tex: str) -> None:
    header_cells = " & ".join(
        f"$\\tau\\!=\\!{tau:g}$, $N\\!=\\!{N}$" for tau, N in TABLE_CELLS)
    lines = [
        r"\begin{tabular}{lr" + "r" * len(TABLE_CELLS) + "}",
        r"\toprule",
        f"Model & $n$ & {header_cells} \\\\",
        r"\midrule",
    ]
    for model in MODEL_ORDER:
        s = summary[model]
        vals = " & ".join(
            f"{s[f'tau{tau}'][f'N{N}']['reject_records_exact']:.1f}\\%" for tau, N in TABLE_CELLS)
        lines.append(f"{DISPLAY[model]} & {s['n_records']} & {vals} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description='Per-model rejection rates of the state-width screen on the full-grid survey.')
    p.add_argument("--inputs", nargs="+",
                   default=["results/full_grid_attention/*.json", "results/full_grid_zamba2/*.json"])
    p.add_argument("--robustness_json", default="results/modern_robustness_audit.json")
    p.add_argument("--out_json", default="results/screen_rejection_rates.json")
    p.add_argument("--out_tex", default="../../paper/tables/screen_rejection_rates.tex")
    args = p.parse_args()

    by_model = load_records(args.inputs)
    missing = [m for m in MODEL_ORDER if m not in by_model]
    if missing:
        raise SystemExit(f"missing survey records for: {missing}")
    summary = {m: summarize(by_model[m]) for m in MODEL_ORDER}
    result = {
        "screen": "reject N iff N < j_tau - 1 (equivalently j_tau > N + 1)",
        "unit": "head-prompt records; reject_heads_p95_exact uses per-head p95 over prompts",
        "percentile": "record-level p95: numpy linear (as in the survey tables); per-head p95: nearest-rank",
        "table_cells": [list(c) for c in TABLE_CELLS],
        "models": summary,
        "high_rank_subset": high_rank_subset(args.robustness_json),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    write_table(summary, args.out_tex)
    for m in MODEL_ORDER:
        s = summary[m]
        cells = ", ".join(
            f"tau={t:g},N={N}: exact {s[f'tau{t}'][f'N{N}']['reject_records_exact']:.1f}% "
            f"(j>N {s[f'tau{t}'][f'N{N}']['pct_records_j_gt_N']:.1f}%)" for t, N in TABLE_CELLS)
        print(f"{DISPLAY[m]}: {cells}")
    print(f"wrote {args.out_json}\nwrote {args.out_tex}")


if __name__ == "__main__":
    main()
