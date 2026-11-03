from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from typing import Any

import numpy as np

HIGH_J = 8

SURVEY_SOURCES = [
    ("classical", "results/e3_lm/gpt2.json"),
    ("classical", "results/e3_lm/EleutherAI_pythia-160m.json"),
    ("classical", "results/e3_lm_large/gpt2-medium.json"),
    ("classical", "results/e3_lm_large/EleutherAI_pythia-410m.json"),
    ("modern", "results/full_grid_attention/*.json"),
    ("modern", "results/full_grid_zamba2/*.json"),
]

DISPLAY = {
    "gpt2": "GPT-2 small",
    "EleutherAI/pythia-160m": "Pythia-160M",
    "gpt2-medium": "GPT-2 medium",
    "EleutherAI/pythia-410m": "Pythia-410M",
    "EleutherAI/pythia-1.4b": "Pythia-1.4B",
    "allenai/OLMo-1B-hf": "OLMo-1B",
    "unsloth/Llama-3.2-1B": "Llama-3.2-1B",
    "Zyphra/Zamba2-1.2B": "Zamba2-1.2B",
}


def j_threshold(spectrum: list[float], threshold: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    sigma1 = max(float(s[0]), 1e-12)
    mask = (s / sigma1) <= threshold
    return int(np.argmax(mask) + 1) if mask.any() else int(s.size)


def read_records(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        data = json.load(f)
    return data["records"] if isinstance(data, dict) else data


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q))


def model_dispersion(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_head: dict[tuple[int, int], list[int]] = defaultdict(list)
    prompts = set()
    for r in records:
        by_head[(int(r["layer"]), int(r["head"]))].append(j_threshold(r["spectrum"]))
        prompts.add(int(r["prompt_idx"]))
    heads = sorted(by_head)
    js = [np.asarray(by_head[h], dtype=float) for h in heads]
    iqr = np.asarray([pct(j, 75) - pct(j, 25) for j in js])
    rng = np.asarray([j.max() - j.min() for j in js])
    max_minus_med = np.asarray([j.max() - np.median(j) for j in js])
    high = [j for j in js if j.max() > HIGH_J]
    support = np.asarray([np.mean(j > HIGH_J) for j in high])
    all_j = np.concatenate(js)
    return {
        "n_records": int(all_j.size),
        "n_heads": len(heads),
        "n_prompts": len(prompts),
        "median_j01": float(np.median(all_j)),
        "p95_j01": pct(all_j, 95),
        "iqr_median": float(np.median(iqr)),
        "iqr_p90": pct(iqr, 90),
        "iqr_p95": pct(iqr, 95),
        "iqr_max": float(iqr.max()),
        "range_median": float(np.median(rng)),
        "range_p95": pct(rng, 95),
        "max_minus_median_median": float(np.median(max_minus_med)),
        "max_minus_median_p95": pct(max_minus_med, 95),
        "frac_heads_constant": float(np.mean(rng == 0)),
        "frac_heads_iqr_le1": float(np.mean(iqr <= 1)),
        "high_heads": len(high),
        "high_heads_frac": len(high) / len(heads),
        "high_support_median": float(np.median(support)) if high else None,
        "high_support_p90": pct(support, 90) if high else None,
        "high_heads_always_high": int(np.sum(support == 1.0)) if high else 0,
    }


def long_context_checks() -> dict[str, Any]:
    cells: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for path in sorted(glob.glob("results/long_context/runs/*.json")):
        for r in read_records(path):
            cells[(r["model"], r["task"], int(r["target_T"]))].append(j_threshold(r["spectrum"]))
    task_p95 = [
        {"model": m, "task": t, "T": T, "n": len(v), "p95_j01": pct(np.asarray(v, float), 95)}
        for (m, t, T), v in sorted(cells.items())
    ]
    out: dict[str, Any] = {"task_conditioned_p95": task_p95}
    path = "results/full_long_context_8b_4096/records.json"
    if os.path.exists(path):
        j = np.asarray([j_threshold(r["spectrum"]) for r in read_records(path)], dtype=float)
        out["llama3_8b_T4096"] = {
            "n": int(j.size), "median_j01": float(np.median(j)),
            "p95_j01": pct(j, 95), "max_j01": float(j.max()),
        }
    return out


def fmt_num(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}".rstrip("0").rstrip(".")


def write_table(models: list[dict[str, Any]], out_tex: str) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Model & group & prompts & heads & med.\ IQR & p95 IQR & constant & ever $j_{0.1}\!>\!8$ & med.\ support \\",
        r"\midrule",
    ]
    prev_group = None
    for m in models:
        if prev_group is not None and m["group"] != prev_group:
            lines.append(r"\midrule")
        prev_group = m["group"]
        support = "---" if m["high_support_median"] is None else f"{100 * m['high_support_median']:.1f}\\%"
        lines.append(
            f"{m['display']} & {m['group']} & {m['n_prompts']} & {m['n_heads']} & "
            f"{fmt_num(m['iqr_median'])} & {fmt_num(m['iqr_p95'])} & "
            f"{100 * m['frac_heads_constant']:.1f}\\% & "
            f"{m['high_heads']} ({100 * m['high_heads_frac']:.1f}\\%) & {support} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description='Per-head across-prompt dispersion of j_{0.1} (Appendix E.1).')
    p.add_argument("--out_json", default="results/prompt_dispersion.json")
    p.add_argument("--out_tex", default="../../paper/tables/prompt_dispersion.tex")
    args = p.parse_args()

    models = []
    for group, pattern in SURVEY_SOURCES:
        for path in sorted(glob.glob(pattern)):
            records = read_records(path)
            name = records[0]["model"]
            summary = model_dispersion(records)
            models.append({"model": name, "display": DISPLAY.get(name, name),
                           "group": group, "source": path, **summary})

    result = {
        "definition": {
            "j01": "smallest j with s_j <= 0.1 s_1",
            "per_head_iqr": "75th minus 25th percentile of j01 across prompts, per (layer, head)",
            "constant": "fraction of heads with identical j01 on every prompt",
            "high_support": f"for heads with max_j01 > {HIGH_J}: fraction of prompts with j01 > {HIGH_J}",
        },
        "models": models,
        "long_context_checks": long_context_checks(),
    }
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    write_table(models, args.out_tex)
    print("wrote", args.out_json)
    print("wrote", args.out_tex)
    for m in models:
        print(f"{m['display']:14s} prompts={m['n_prompts']:2d} heads={m['n_heads']:4d} "
              f"IQR med/p95/max={m['iqr_median']:.2f}/{m['iqr_p95']:.2f}/{m['iqr_max']:.2f} "
              f"range med/p95={m['range_median']:.1f}/{m['range_p95']:.1f} "
              f"const={m['frac_heads_constant']:.3f} iqr<=1={m['frac_heads_iqr_le1']:.3f} "
              f"high={m['high_heads']} support med={m['high_support_median']} "
              f"always_high={m['high_heads_always_high']}")


if __name__ == "__main__":
    main()
