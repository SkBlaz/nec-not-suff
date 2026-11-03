from __future__ import annotations
import glob
import json
import os
import sys

import numpy as np
import pandas as pd


def load_dir(pattern: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(pattern):
        try:
            d = json.load(open(f))
            rows.append({k: v for k, v in d.items() if k != 'loss_trajectory'})
        except (json.JSONDecodeError, OSError) as e:
            print(f'[skip {f}: {e}]', file=sys.stderr)
    return pd.DataFrame(rows)


def main():
    print('=== mamba sweep ===')
    df_m = load_dir('results/mamba_sweep/*.json')
    if df_m.empty:
        print('  empty')
    else:
        print(df_m.groupby(['family', 'model_type', 'N']).agg(
            ratio_med=('ratio', 'median'),
            ratio_p25=('ratio', lambda x: float(np.percentile(x, 25))),
            ratio_p75=('ratio', lambda x: float(np.percentile(x, 75))),
            n=('ratio', 'count'),
        ).round(3))
        df_m.to_csv('results/mamba_summary.csv', index=False)

    print('\n=== LM end-to-end ===')
    df_lm = load_dir('results/lm_train/*.json')
    if df_lm.empty:
        print('  empty')
    else:
        df_lm.to_csv('results/lm_train_summary.csv', index=False)
        print(df_lm.groupby(['model_name', 'N']).agg(
            ratio_med=('ratio', 'median'),
            ratio_p25=('ratio', lambda x: float(np.percentile(x, 25))),
            ratio_p75=('ratio', lambda x: float(np.percentile(x, 75))),
            n=('ratio', 'count'),
        ).round(3))

    print('\n=== mamba vs value-linear: head-to-head ===')
    df_v = load_dir('results/e1/*.json')
    if not df_v.empty:
        df_v = df_v[df_v['family'].isin(['retrieval', 'retrieval_clean', 'smooth', 'interp'])]
        df_v = df_v.assign(model_type='value_linear')
    if df_m.empty or df_v.empty:
        print('  not enough data')
        return
    df_m_lim = df_m[df_m['N'].isin([8, 16, 32, 64]) & df_m['seed'].isin([0, 1])]
    df_v_lim = df_v[df_v['N'].isin([8, 16, 32, 64]) & df_v['seed'].isin([0, 1])]
    rows = []
    for fam in ['retrieval', 'retrieval_clean', 'smooth', 'interp']:
        for N in [8, 16, 32, 64]:
            v = df_v_lim[(df_v_lim['family'] == fam) & (df_v_lim['N'] == N)]['ratio']
            m1 = df_m_lim[(df_m_lim['family'] == fam) & (df_m_lim['N'] == N)
                          & (df_m_lim['model_type'] == 'mamba1')]['ratio']
            m2 = df_m_lim[(df_m_lim['family'] == fam) & (df_m_lim['N'] == N)
                          & (df_m_lim['model_type'] == 'mamba2')]['ratio']
            rows.append({
                'family': fam, 'N': N,
                'value_linear_med': float(v.median()) if len(v) else None,
                'mamba1_med': float(m1.median()) if len(m1) else None,
                'mamba2_med': float(m2.median()) if len(m2) else None,
                'mamba1_violates': float(m1.mean() < 1.0) if len(m1) else None,
                'n_v': int(len(v)), 'n_m1': int(len(m1)), 'n_m2': int(len(m2)),
            })
    h2h = pd.DataFrame(rows)
    print(h2h.to_string(index=False))
    h2h.to_csv('results/mamba_vs_value_linear.csv', index=False)
    json.dump(rows, open('results/mamba_vs_value_linear.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
