from __future__ import annotations

import argparse
import json
import os

import numpy as np

MODELS = [
    ("GPT-2 small  ", "results/e3_lm/gpt2.json"),
    ("GPT-2 medium ", "results/e3_lm_large/gpt2-medium.json"),
    ("Pythia-160M  ", "results/e3_lm/EleutherAI_pythia-160m.json"),
    ("Pythia-410M  ", "results/e3_lm_large/EleutherAI_pythia-410m.json"),
]


def j_threshold(spectrum: list[float], tau: float = 0.1) -> int:
    s = np.asarray(spectrum, dtype=float)
    idx = np.nonzero(s / max(s[0], 1e-12) <= tau)[0]
    return int(idx[0]) + 1 if idx.size else int(s.size) + 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_tex", default="../../paper/tables/lm_attention.tex")
    args = p.parse_args()
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"model & layers & heads & median $j_{0.1}$ & \% $j_{0.1}\!\le\!4$ & \% $j_{0.1}\!\le\!8$ & median coh. \\",
        r"\midrule",
    ]
    for name, path in MODELS:
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        d = json.load(open(path))
        js = np.array([j_threshold(r["spectrum"]) for r in d["records"]])
        coh = np.array([r.get("coherence_median", np.nan) for r in d["records"]], dtype=float)
        lines.append(
            f"{name} & {d['n_layer']} & {d['n_head']} & {np.median(js):.0f} & "
            f"{100 * np.mean(js <= 4):.0f}\\% & {100 * np.mean(js <= 8):.0f}\\% & {np.nanmedian(coh):.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(args.out_tex), exist_ok=True)
    with open(args.out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out_tex}")


if __name__ == "__main__":
    main()
