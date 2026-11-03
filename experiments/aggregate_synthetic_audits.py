from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def op_norm_summary() -> dict | None:
    rows = [json.load(open(f)) for f in sorted(glob.glob('results/validate_op_norm/*_N*_s*.json'))]
    if not rows:
        return None
    disc = np.array([abs(r['err200'] - r['err30']) / max(r['err200'], 1e-12) for r in rows])
    worst = rows[int(np.argmax(disc))]
    cells = defaultdict(list)
    for r in rows:
        cells[(r['family'], r['N'])].append(r)
    per_cell = []
    for (fam, N), rs in sorted(cells.items()):
        m30 = float(np.median([r['ratio30'] for r in rs]))
        m200 = float(np.median([r['ratio200'] for r in rs]))
        per_cell.append(dict(family=fam, N=N, n=len(rs), median_ratio30=m30,
                             median_ratio200=m200, abs_shift=abs(m200 - m30)))
    out = dict(
        n_runs=len(rows),
        median_abs_rel_discrepancy_pct=float(np.median(disc) * 100),
        mean_abs_rel_discrepancy_pct=float(np.mean(disc) * 100),
        max_abs_rel_discrepancy_pct=float(np.max(disc) * 100),
        max_discrepancy_cell=dict(family=worst['family'], N=worst['N'], seed=worst['seed']),
        max_median_ratio_shift=float(max(c['abs_shift'] for c in per_cell)),
        per_cell=per_cell,
    )
    json.dump(out, open('results/validate_op_norm/summary.json', 'w'), indent=2)
    print(f"op-norm: {len(rows)} runs, median |30-200| = {out['median_abs_rel_discrepancy_pct']:.3f}%, "
          f"max = {out['max_abs_rel_discrepancy_pct']:.2f}%")
    return out


def dv16_summary() -> dict | None:
    files = sorted(glob.glob('results/e2_shared_dv16/*_N*_s*.json'))
    if not files:
        return None
    groups = defaultdict(list)
    for f in files:
        tag = re.match(r'(.+)_N\d+_s\d+\.json', os.path.basename(f)).group(1)
        r = json.load(open(f))
        groups[(tag, r['N'])].append(r)
    cells = []
    for (tag, N), rs in sorted(groups.items()):
        errs = [r['achieved_error'] for r in rs if r.get('achieved_error') is not None]
        cells.append(dict(setting=tag, N=N, n=len(rs), n_failed=len(rs) - len(errs),
                          median_achieved_error=float(np.median(errs)) if errs else None))
    json.dump({'cells': cells}, open('results/e2_shared_dv16/summary.json', 'w'), indent=2)
    print(f'dv16: {len(files)} records in {len(cells)} cells')
    return {'cells': cells}


if __name__ == '__main__':
    op_norm_summary()
    dv16_summary()
