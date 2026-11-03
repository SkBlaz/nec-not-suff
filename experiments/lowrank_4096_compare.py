from __future__ import annotations

import argparse
import json
import os

import numpy as np

TAUS = (0.2, 0.1, 0.05, 0.01)


def j_threshold(spectrum: list[float], tau: float) -> int:
    s = np.asarray(spectrum, dtype=float)
    idx = np.nonzero(s / max(s[0], 1e-12) <= tau)[0]
    return int(idx[0]) + 1 if idx.size else int(s.size) + 1


def key(r: dict) -> tuple:
    return (r["task"], int(r["target_T"]), int(r["example_idx"]), int(r["layer"]), int(r["head"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="results/full_long_context_8b_4096/records.json")
    p.add_argument("--audit", default="results/lowrank_4096_audit/hi_q_records.json")
    p.add_argument("--out_json", default="results/lowrank_4096_audit/comparison.json")
    args = p.parse_args()
    base = {key(r): r for r in json.load(open(args.baseline))["records"]}
    audit = json.load(open(args.audit))["records"]
    matched = [(base[key(r)], r) for r in audit if key(r) in base]
    out = dict(n_audit=len(audit), n_matched=len(matched), taus=list(TAUS), agree={}, max_abs_diff={})
    for tau in TAUS:
        d = [abs(j_threshold(b["spectrum"], tau) - j_threshold(a["spectrum"], tau)) for b, a in matched]
        out["agree"][str(tau)] = int(sum(x == 0 for x in d))
        out["max_abs_diff"][str(tau)] = int(max(d)) if d else None
    norm = lambda r: np.asarray(r["spectrum"], dtype=float) / max(float(r["spectrum"][0]), 1e-12)
    out["max_normalized_spectrum_diff"] = max((float(np.max(np.abs(norm(b) - norm(a)))) for b, a in matched), default=None)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
