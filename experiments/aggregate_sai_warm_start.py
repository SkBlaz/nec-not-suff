from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def panel(name: str, base: list[dict], sai: list[dict]) -> dict:
    out = dict(
        panel=name,
        n_random=len(base),
        n_sai=len(sai),
        random_err=float(np.median([r["achieved_error"] for r in base])),
        sai_err=float(np.median([r["achieved_error"] for r in sai])),
        random_loss=float(np.median([r["final_loss"] for r in base])),
        sai_loss=float(np.median([r["final_loss"] for r in sai])),
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_json", default="results/sai_warm_start_summary.json")
    args = p.parse_args()

    summary = []
    sai_e6 = [json.load(open(f)) for f in sorted(glob.glob("results/sai_e6/*.json"))]
    base_e6 = [json.load(open(f)) for f in sorted(glob.glob("results/e1/retrieval_clean_N64_s*.json"))]
    if sai_e6 and base_e6:
        row = panel("retrieval-clean cliff, 5k steps", base_e6, sai_e6)
        row["result"] = ("loss down, operator error unchanged"
                         if row["sai_loss"] < row["random_loss"] else "no loss improvement")
        summary.append(row)

    names = sorted(os.path.basename(f) for f in glob.glob("results/sai_lm_train/*.json"))
    names = [n for n in names if os.path.exists(os.path.join("results/lm_train", n))]
    if names:
        base = [json.load(open(os.path.join("results/lm_train", n))) for n in names]
        sai = [json.load(open(os.path.join("results/sai_lm_train", n))) for n in names]
        row = panel("cached GPT-2 heads, 8k steps", base, sai)
        better = sum(s["achieved_error"] < b["achieved_error"] for b, s in zip(base, sai))
        row["result"] = f"mixed: {better} lower error, {len(names) - better} higher"
        summary.append(row)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(dict(summary=summary, lm_paired_files=names), f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
