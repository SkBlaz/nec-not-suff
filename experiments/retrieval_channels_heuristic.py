from __future__ import annotations
import argparse
import json
import os
import sys
from glob import glob

import numpy as np


def participation_ratio(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    s = s[s > 0]
    if s.size == 0:
        return 0.0
    num = float(s.sum()) ** 2
    den = float((s * s).sum())
    return num / max(den, 1e-30)


def effective_rank_10pct(s: np.ndarray) -> int:
    s = np.asarray(s, dtype=np.float64)
    if s.size == 0 or s[0] <= 0:
        return 0
    rel = s / s[0]
    below = np.where(rel <= 0.1)[0]
    if below.size == 0:
        return int(s.size)
    return int(below[0] + 1)


def process_file(path: str) -> list[dict]:
    d = json.load(open(path))
    out = []
    for r in d['records']:
        s = np.array(r['spectrum'], dtype=np.float64)
        pr = participation_ratio(s)
        j10 = effective_rank_10pct(s)
        out.append(dict(
            model=r['model'],
            layer=r['layer'],
            head=r['head'],
            prompt_idx=r['prompt_idx'],
            T=r['T'],
            sigma1=float(s[0]) if s.size else 0.0,
            d_h_retr_hat=pr,
            j_10pct=j10,
            coherence_median=r.get('coherence_median', float('nan')),
        ))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', nargs='+',
                   default=['results/e3_lm/gpt2.json',
                            'results/e3_lm/EleutherAI_pythia-160m.json',
                            'results/e3_lm_large/gpt2-medium.json',
                            'results/e3_lm_large/EleutherAI_pythia-410m.json'])
    p.add_argument('--out', default='results/retrieval_channels_summary.json')
    args = p.parse_args()
    rows: list[dict] = []
    for f in args.inputs:
        if not os.path.exists(f):
            print(f'[skip missing] {f}', file=sys.stderr)
            continue
        rs = process_file(f)
        rows.extend(rs)
        print(f'{f}: {len(rs)} records')
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r['model'], []).append(r)
    summary = {}
    for m, rs in by_model.items():
        arr = np.array([r['d_h_retr_hat'] for r in rs], dtype=np.float64)
        j_arr = np.array([r['j_10pct'] for r in rs], dtype=np.float64)
        coh = np.array([r['coherence_median'] for r in rs], dtype=np.float64)
        summary[m] = dict(
            n_records=len(rs),
            d_h_retr_hat={
                'median': float(np.median(arr)),
                'p10': float(np.percentile(arr, 10)),
                'p25': float(np.percentile(arr, 25)),
                'p75': float(np.percentile(arr, 75)),
                'p90': float(np.percentile(arr, 90)),
                'frac_le_2': float((arr <= 2.0).mean()),
                'frac_le_4': float((arr <= 4.0).mean()),
                'frac_le_8': float((arr <= 8.0).mean()),
            },
            j_10pct={
                'median': float(np.median(j_arr)),
                'p25': float(np.percentile(j_arr, 25)),
                'p75': float(np.percentile(j_arr, 75)),
            },
            coherence_median={
                'median': float(np.nanmedian(coh)),
                'p10': float(np.nanpercentile(coh, 10)),
                'p90': float(np.nanpercentile(coh, 90)),
            },
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({'summary_by_model': summary, 'rows': rows}, open(args.out, 'w'), indent=2)
    print(f'wrote {args.out}  ({len(rows)} rows, {len(by_model)} models)')
    for m, s in summary.items():
        d = s['d_h_retr_hat']
        print(f'  {m:30s}  n={s["n_records"]:5d}  '
              f'd_h_retr_hat: median={d["median"]:.2f}  p25={d["p25"]:.2f}  p75={d["p75"]:.2f}  '
              f'frac<=2:{d["frac_le_2"]*100:.1f}%  frac<=4:{d["frac_le_4"]*100:.1f}%  '
              f'frac<=8:{d["frac_le_8"]*100:.1f}%')


if __name__ == '__main__':
    main()
