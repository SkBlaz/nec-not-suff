from __future__ import annotations
import glob
import json
import os
import shutil

import numpy as np
import matplotlib.pyplot as plt

import paper_style
from paper_style import DIVERGING_CMAP, N_COLORS_4

paper_style.apply_style()


def plot_budget_curves(in_dir: str, out_pdf: str):
    paths = sorted(glob.glob(f'{in_dir}/unsloth_Llama-3.2-1B_L*_curve.json'),
                   key=lambda p: json.load(open(p))['layer'])
    if not paths:
        print(f'No curve files in {in_dir}')
        return
    n = len(paths)
    fig, axs = plt.subplots(1, n, figsize=(1.9 * n, 2.55), sharey=True,
                            constrained_layout=True)
    if n == 1:
        axs = [axs]
    legend_handles = None
    legend_labels = None
    for ax, p in zip(axs, paths):
        d = json.load(open(p))
        L = d['layer']
        recs = d['records']
        Ns = [r['uniform_N'] for r in recs]
        totals = [r['total'] for r in recs]
        ppl_full = recs[0]['ppl_full']
        ppl_prop = [r['ppl_prop'] for r in recs]
        ppl_unif = [r['ppl_unif'] for r in recs]
        ax.plot(totals, ppl_unif, '-o', color=N_COLORS_4[0], label='uniform',
                markersize=4.0, linewidth=1.4)
        ax.plot(totals, ppl_prop, '-s', color=N_COLORS_4[2], label='diagnostic',
                markersize=4.0, linewidth=1.4)
        ax.axhline(ppl_full, color=N_COLORS_4[1], linestyle='--', alpha=0.7, label='full attention')
        for tot, pp, pu in zip(totals, ppl_prop, ppl_unif):
            if pp < pu - 0.05:
                dy = -9 if pp - ppl_full > 2.0 else 5
                last = tot == max(totals)
                ax.annotate(f'{pu - pp:+.1f}', xy=(tot, pp),
                             xytext=(3 if last else 0, dy), textcoords='offset points',
                             ha='right' if last else 'center', fontsize=7.5,
                             color=N_COLORS_4[2])
        ax.set_xlabel('total state', fontsize=8.5)
        if ax is axs[0]:
            ax.set_ylabel('PPL', fontsize=8.5)
        ax.tick_params(axis='both', labelsize=7.5)
        j = np.array(d['j_thr_layer'])
        ax.set_title(f'Layer {L}\n'
                      f'$j_{{0.1}}\\in[{int(j.min())},{int(j.max())}]$', fontsize=8.5)
        ax.grid(alpha=0.3)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc='upper center',
                   bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=7.0,
                   frameon=False)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.savefig(out_pdf, bbox_inches='tight')
    plt.close()
    print(f'Wrote {out_pdf}')


def plot_layerwise_heatmap(in_dir: str, out_pdf: str):
    paths = sorted(glob.glob(f'{in_dir}/unsloth_Llama-3.2-1B_L*_N*.json'))
    if not paths:
        return
    layers = sorted(set(json.load(open(p))['layer'] for p in paths))
    Ns = sorted(set(json.load(open(p))['uniform_N'] for p in paths))
    grid = np.full((len(layers), len(Ns)), np.nan)
    for p in paths:
        d = json.load(open(p))
        i = layers.index(d['layer'])
        j = Ns.index(d['uniform_N'])
        if d['ppl_prop'] == d['ppl_unif']:
            continue
        grid[i, j] = d['ppl_unif'] - d['ppl_prop']
    fig, ax = plt.subplots(figsize=(5.0, 6.0))
    vmax = max(np.nanmax(np.abs(grid)), 1e-6)
    im = ax.imshow(grid, aspect='auto', cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(Ns)))
    ax.set_xticklabels([f'N={n}' for n in Ns])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f'L{l}' for l in layers])
    for i in range(len(layers)):
        for j in range(len(Ns)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f'{grid[i, j]:+.2f}', ha='center', va='center',
                        fontsize=8, color='black')
    plt.colorbar(im, label='PPL gain (uniform - prop, positive = prop better)')
    ax.set_title('Llama-3.2-1B  per-layer gain at different total budgets')
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches='tight')
    plt.close()
    print(f'Wrote {out_pdf}')


def main():
    curve_out = 'figures/p1_budget_curves.pdf'
    plot_budget_curves('results/p1_predict_verify', curve_out)
    plot_layerwise_heatmap('results/p1_predict_verify',
                            'figures/p1_layer_budget_heatmap.pdf')
    root_fig_dir = os.path.join('..', 'figures')
    if os.path.isdir(root_fig_dir) and os.path.exists(curve_out):
        shutil.copy2(curve_out, os.path.join(root_fig_dir, os.path.basename(curve_out)))


if __name__ == '__main__':
    main()
