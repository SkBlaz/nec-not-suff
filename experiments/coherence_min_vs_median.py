from __future__ import annotations
import json
import os

os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd


def main():
    df = pd.read_csv('results/coherence_extended.csv')
    sub = df.dropna(subset=['coherence_median', 'coherence_min', 'ratio_smallN']).copy()
    sub = sub[(sub['coherence_median'] > 0) & (sub['ratio_smallN'] > 0)]
    eps = 1e-10
    sub['lcm'] = np.log10(sub['coherence_median'].clip(lower=eps))
    sub['lcl'] = np.log10(sub['coherence_min'].clip(lower=eps))
    sub['lr'] = np.log10(sub['ratio_smallN'])
    print(f'n usable cells: {len(sub)}')
    print(f'  by source : {sub["source"].value_counts().to_dict()}')

    pearson_med = float(np.corrcoef(sub['lcm'], sub['lr'])[0, 1])
    pearson_min = float(np.corrcoef(sub['lcl'], sub['lr'])[0, 1])
    pearson_med_min = float(np.corrcoef(sub['lcm'], sub['lcl'])[0, 1])

    slope_med, intercept_med = np.polyfit(sub['lcm'], sub['lr'], 1)
    pred_med = slope_med * sub['lcm'] + intercept_med
    r2_med = 1 - float(np.sum((sub['lr'] - pred_med) ** 2)
                       / np.sum((sub['lr'] - sub['lr'].mean()) ** 2))

    slope_min, intercept_min = np.polyfit(sub['lcl'], sub['lr'], 1)
    pred_min = slope_min * sub['lcl'] + intercept_min
    r2_min = 1 - float(np.sum((sub['lr'] - pred_min) ** 2)
                       / np.sum((sub['lr'] - sub['lr'].mean()) ** 2))

    print(f'\nMedian-coherence regressor:')
    print(f'  Pearson r = {pearson_med:.3f},  R^2 = {r2_med:.3f},  '
          f'slope = {slope_med:.2f}')
    print(f'\nMin-coherence (worst pair) regressor:')
    print(f'  Pearson r = {pearson_min:.3f},  R^2 = {r2_min:.3f},  '
          f'slope = {slope_min:.2f}')
    print(f'\nMin vs median: r = {pearson_med_min:.3f}')
    summary = dict(
        n=len(sub),
        median=dict(pearson=pearson_med, r2=r2_med, slope=slope_med),
        min=dict(pearson=pearson_min, r2=r2_min, slope=slope_min),
        cross=dict(pearson_med_min=pearson_med_min),
    )
    json.dump(summary, open('results/coherence_min_vs_median.json', 'w'), indent=2)
    plot(sub, slope_med, intercept_med, pearson_med, r2_med, 'figures/coherence_vs_ratio.pdf')


def plot(sub: pd.DataFrame, slope: float, intercept: float, r: float, r2: float, out: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from paper_style import apply_style, FAMILY_COLORS
    apply_style()
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    groups = [(f, sub[(sub['source'] == 'e1') & (sub['family'] == f)]) for f in sorted(sub.loc[sub['source'] == 'e1', 'family'].unique())]
    groups.append(('alpha', sub[sub['source'] == 'e5']))
    for name, d in groups:
        label = r'E5 $\alpha$-sweep' if name == 'alpha' else name.replace('_', ' ')
        ax.scatter(d['coherence_median'].clip(lower=1e-10), d['ratio_smallN'], s=38, label=label,
                   color=FAMILY_COLORS.get(name, '#999999'), edgecolor='k', linewidth=0.4, alpha=0.85)
    xs = np.linspace(sub['lcm'].min(), sub['lcm'].max(), 30)
    ax.plot(10 ** xs, 10 ** (slope * xs + intercept), 'k--', lw=1.4, alpha=0.6,
            label=fr'fit: slope ${slope:.2f}$, $r={r:.2f}$, $R^2={r2:.2f}$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('cross-split coherence (median principal cosine)')
    ax.set_ylabel(r'median ratio at small $N$')
    ax.grid(True, which='both', alpha=0.25)
    ax.legend(loc='lower left', fontsize=7.5, framealpha=0.9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
