from __future__ import annotations
import json
import os

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import numpy as np
import pandas as pd

from spectrum import build_target, semiseparable_spectrum, split_coherence


def collect_e1(df_e1: pd.DataFrame) -> list[dict]:
    rows = []
    for (fam, seed), grp in df_e1.groupby(['family', 'seed']):
        T = int(grp['T'].iloc[0])
        d = 8 if fam != 'retrieval_clean' else 64
        K_mem = int(grp['K_mem'].iloc[0])
        try:
            _, _, A = build_target(fam, T=T, d=d, K_mem=K_mem, seed=int(seed))
        except Exception as e:
            print('skip', fam, seed, e)
            continue
        coh = split_coherence(A, k=6, n_splits=12)
        small = grp[grp['N'].isin([8, 16, 32])]
        ratio_med = float(small['ratio'].median()) if not small.empty else float('nan')
        s = semiseparable_spectrum(A, n_top=4)
        rows.append(dict(
            source='e1',
            family=fam,
            alpha=float('nan'),
            seed=int(seed),
            coherence_median=coh.get('median_principal_cos', float('nan')),
            coherence_min=coh.get('min_principal_cos', float('nan')),
            sigma1=float(s[0]),
            ratio_smallN=ratio_med,
        ))
    return rows


def collect_e5(e5_dir: str) -> list[dict]:
    rows: list[dict] = []
    by = {}
    for f in os.listdir(e5_dir):
        d = json.load(open(os.path.join(e5_dir, f)))
        alpha = d.get('alpha')
        seed = d.get('seed')
        N = d.get('N')
        pred = d.get('predicted_lower_bound', 0)
        err = d.get('achieved_error', 1)
        if alpha is None or seed is None:
            continue
        key = (alpha, seed)
        by.setdefault(key, []).append((N, pred, err))
    for (alpha, seed), runs in sorted(by.items()):
        small = [(p, e) for (N, p, e) in runs if N in (16, 32) and p > 0]
        if not small:
            continue
        ratio_med = float(np.median([e / p for p, e in small]))
        T = 512
        d_dim = 8
        K_mem = 64
        _, _, A = build_target('alpha', T=T, d=d_dim, K_mem=K_mem, seed=int(seed), alpha=alpha)
        coh = split_coherence(A, k=6, n_splits=12)
        s = semiseparable_spectrum(A, n_top=4)
        rows.append(dict(
            source='e5',
            family=f'alpha={alpha:.3f}',
            alpha=alpha,
            seed=int(seed),
            coherence_median=coh.get('median_principal_cos', float('nan')),
            coherence_min=coh.get('min_principal_cos', float('nan')),
            sigma1=float(s[0]),
            ratio_smallN=ratio_med,
        ))
    return rows


def main():
    from plots import load
    df_e1 = load('results/e1/*.json')
    rows = collect_e1(df_e1)
    print(f'E1 rows: {len(rows)}')
    rows += collect_e5('results/e5_alpha')
    print(f'E1+E5 rows: {len(rows)}')
    df = pd.DataFrame(rows)
    df.to_csv('results/coherence_extended.csv', index=False)
    print('wrote results/coherence_extended.csv')

    sub = df.dropna(subset=['ratio_smallN', 'coherence_median'])
    ok = (sub['ratio_smallN'] > 0) & (sub['coherence_median'] > 0)
    sub = sub[ok]
    lc = np.log10(sub['coherence_median'] + 1e-6)
    lr = np.log10(sub['ratio_smallN'])
    slope, intercept = np.polyfit(lc, lr, 1)
    pred = slope * lc + intercept
    r2 = 1 - np.sum((lr - pred) ** 2) / np.sum((lr - lr.mean()) ** 2)
    pearson = float(np.corrcoef(lc, lr)[0, 1])
    print(f'n={len(sub)}, slope={slope:.3f}, R^2={r2:.3f}, Pearson r (log-log)={pearson:.3f}')


if __name__ == '__main__':
    main()
