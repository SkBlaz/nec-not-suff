from __future__ import annotations
import glob
import json
import os
import numpy as np
import pandas as pd

def main():
    rows = []
    for f in sorted(glob.glob('results/e11_adversarial/*.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if 'test_mse' not in d:
            continue
        rows.append(d)
    df = pd.DataFrame(rows)
    print(f'{len(df)} rows')
    if df.empty:
        return
    df.to_csv('results/e11_adversarial.csv', index=False)
    print('wrote results/e11_adversarial.csv')

    g = df.groupby(['target', 'model', 'N']).agg(
        rel_mse_mean=('relative_mse', 'mean'),
        rel_mse_std=('relative_mse', 'std'),
        test_mse_mean=('test_mse', 'mean'),
        test_mse_std=('test_mse', 'std'),
        baseline_mse_mean=('baseline_mse', 'mean'),
        n_seeds=('seed', 'count'),
    ).reset_index()
    print(g.to_string())
    g.to_csv('results/e11_summary.csv', index=False)

    pivot = g.pivot_table(index=['target', 'N'], columns='model',
                           values='rel_mse_mean').reset_index()
    if 'value_linear' in pivot.columns and 'mamba1' in pivot.columns:
        pivot['gap_vl_mamba1'] = pivot['value_linear'] - pivot['mamba1']
        pivot['gap_vl_mamba2'] = pivot['value_linear'] - pivot.get('mamba2', np.nan)
        pivot.to_csv('results/e11_separation_gap.csv', index=False)
        print('\nSeparation gap (value_linear - mamba1):')
        print(pivot[['target', 'N', 'value_linear', 'mamba1', 'mamba2', 'gap_vl_mamba1', 'gap_vl_mamba2']].to_string())

    print('\n=== Headline ===')
    for tgt in df['target'].unique():
        sub = df[df['target'] == tgt]
        for mdl in ['value_linear', 'mamba1', 'mamba2']:
            sub2 = sub[sub['model'] == mdl]
            if sub2.empty:
                continue
            print(f"  {tgt:25s} {mdl:13s}: rel_mse={sub2['relative_mse'].mean():.3f} +/- {sub2['relative_mse'].std():.3f} (n={len(sub2)})")


if __name__ == '__main__':
    main()
