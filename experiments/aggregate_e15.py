from __future__ import annotations
import glob
import json
import os
import numpy as np
import pandas as pd


def main():
    rows = []
    for f in sorted(glob.glob('results/e15_coh/*.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        rows.append(d)
    df = pd.DataFrame(rows)
    if df.empty:
        print('no E15 results yet')
        return
    print(f'{len(df)} runs')
    df = df.drop_duplicates(subset=['family', 'R', 'N', 'seed', 'alpha',
                                    'achieved_error', 'coherence_median'])
    print(f'{len(df)} distinct runs')
    df.to_csv('results/e15_coh.csv', index=False)

    df = df.dropna(subset=['ratio', 'coherence_median'])
    df = df[(df['ratio'] > 0) & (df['ratio'] < 1e10)]
    print(f'after filter (finite ratio): {len(df)}')

    lc = np.log10(df['coherence_median'].values + 1e-6)
    lr = np.log10(df['ratio'].values)
    slope, intercept = np.polyfit(lc, lr, 1)
    pred = slope * lc + intercept
    r2 = 1 - np.sum((lr - pred) ** 2) / np.sum((lr - lr.mean()) ** 2)
    pearson = float(np.corrcoef(lc, lr)[0, 1])
    print(f'\nMedian coherence vs ratio (log-log):')
    print(f'  n={len(df)}, slope={slope:.3f}, R^2={r2:.3f}, Pearson={pearson:.3f}')

    if 'coherence_min' in df.columns and df['coherence_min'].notna().any():
        sub = df.dropna(subset=['coherence_min'])
        sub = sub[sub['coherence_min'] > 0]
        if len(sub) > 5:
            lcm = np.log10(sub['coherence_min'].values + 1e-6)
            lrm = np.log10(sub['ratio'].values)
            slope_m, intercept_m = np.polyfit(lcm, lrm, 1)
            pred_m = slope_m * lcm + intercept_m
            r2_m = 1 - np.sum((lrm - pred_m) ** 2) / np.sum((lrm - lrm.mean()) ** 2)
            pearson_m = float(np.corrcoef(lcm, lrm)[0, 1])
            print(f'\nMin coherence vs ratio:')
            print(f'  n={len(sub)}, slope={slope_m:.3f}, R^2={r2_m:.3f}, Pearson={pearson_m:.3f}')

    print('\n=== Per-family stats ===')
    for fam in df['family'].unique():
        sub = df[df['family'] == fam]
        if len(sub) > 5:
            lc = np.log10(sub['coherence_median'].values + 1e-6)
            lr = np.log10(sub['ratio'].values)
            try:
                pearson = float(np.corrcoef(lc, lr)[0, 1])
            except Exception:
                pearson = float('nan')
            print(f'  {fam:30s} n={len(sub)} median_coh={sub["coherence_median"].median():.4f} median_ratio={sub["ratio"].median():.2f} pearson={pearson:.3f}')


if __name__ == '__main__':
    main()
