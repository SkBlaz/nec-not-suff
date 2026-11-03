from __future__ import annotations

import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

import paper_style
from paper_style import N_COLORS_4

paper_style.apply_style()


def load_jsons(pattern: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(pattern)):
        try:
            rows.append(json.load(open(f)))
        except Exception:
            continue
    return pd.DataFrame(rows)


MODEL_LABELS = {'value_linear': 'ValueLinearSSM', 'mamba1': 'ValueSelectiveSSM',
                'mamba2': 'SharedValueSelectiveSSM', 'attention': 'attention'}


def plot_e11(out_dir: str = 'figures'):
    df = load_jsons('results/e11_adversarial/*.json')
    if df.empty or 'test_mse' not in df.columns:
        print('E11: no data with test_mse')
        return
    df['relative_mse'] = df['test_mse'] / df['baseline_mse'].clip(lower=1e-12)
    g = df.groupby(['target', 'model', 'N']).agg(
        rel_mse_mean=('relative_mse', 'mean'),
        rel_mse_std=('relative_mse', 'std'),
        n=('seed', 'count'),
    ).reset_index()

    targets = sorted(df['target'].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.2),
                              sharey=True)
    if len(targets) == 1:
        axes = [axes]
    color_map = {'value_linear': N_COLORS_4[0], 'mamba1': N_COLORS_4[1],
                 'mamba2': N_COLORS_4[2]}
    for ax, tgt in zip(axes, targets):
        sub = g[g['target'] == tgt]
        for mdl in ['value_linear', 'mamba1', 'mamba2']:
            ss = sub[sub['model'] == mdl].sort_values('N')
            if ss.empty:
                continue
            ax.errorbar(ss['N'], ss['rel_mse_mean'], yerr=ss['rel_mse_std'],
                        marker='o', label=MODEL_LABELS[mdl],
                        color=color_map[mdl], capsize=3)
        ax.set_xscale('log', base=2)
        ax.set_xlabel(r'state dim $N$')
        ax.set_title(tgt.replace('_', '-'))
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=0.7,
                    label='no-info baseline')
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r'$\mathrm{MSE}\,/\,\mathrm{MSE_{baseline}}$')
    axes[-1].legend(loc='best', fontsize=7)
    fig.tight_layout()
    out = f'{out_dir}/e11_adversarial.pdf'
    fig.savefig(out)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)
    plot_e11()
