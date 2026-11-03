from __future__ import annotations
import argparse
import glob
import json
import os

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model_names import pretty_model
from paper_style import apply_style, FAMILY_COLORS, N_COLORS_4, SEQUENTIAL_CMAP, HEATMAP_CMAP

apply_style()

from spectrum import build_target, semiseparable_spectrum, split_coherence
from plots import load


def coherence_table(df_e1: pd.DataFrame, out_csv: str) -> pd.DataFrame:
    rows = []
    df_sub = df_e1[df_e1['seed'].isin([0, 1, 2])]
    for (fam, seed), grp in df_sub.groupby(['family', 'seed']):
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
            family=fam, seed=int(seed),
            coherence_median=coh.get('median_principal_cos', float('nan')),
            coherence_min=coh.get('min_principal_cos', float('nan')),
            sigma1=float(s[0]),
            ratio_smallN=ratio_med,
        ))
        print(f"  {fam} s{seed}: coh_med={coh.get('median_principal_cos', 0):.4g}  ratio={ratio_med:.4g}")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f'wrote {out_csv}  ({len(df)} rows)')
    return df


def coherence_plot(df: pd.DataFrame, out: str) -> None:
    df = df.dropna(subset=['ratio_smallN', 'coherence_median'])
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    families = sorted(df['family'].unique())
    for fam in families:
        d = df[df['family'] == fam]
        ax.scatter(d['coherence_median'], d['ratio_smallN'],
                   s=42, label=fam.replace('_', ' '),
                   color=FAMILY_COLORS.get(fam, 'k'), edgecolor='k', linewidth=0.4, alpha=0.85)
    coh = df['coherence_median'].values
    ratio = df['ratio_smallN'].values
    ok = (coh > 0) & (ratio > 0) & np.isfinite(coh) & np.isfinite(ratio)
    if ok.sum() > 4:
        lx = np.log10(coh[ok] + 1e-6)
        ly = np.log10(ratio[ok])
        coef = np.polyfit(lx, ly, 1)
        xs = np.linspace(lx.min(), lx.max(), 30)
        ys = coef[0] * xs + coef[1]
        ax.plot(10**xs, 10**ys, 'k--', lw=1.4, alpha=0.6,
                label=fr'fit slope $={coef[0]:.2f}$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('cross-split coherence (median principal-cos)')
    ax.set_ylabel(r'median ratio at $N\in\{8,16,32\}$')
    ax.set_title('Bound looseness anti-correlates with cross-split coherence')
    ax.grid(True, which='both', alpha=0.25)
    ax.legend(loc='lower left', fontsize=8.5, framealpha=0.9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def load_e5(glob_pat: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(glob_pat)):
        with open(f) as fh:
            d = json.load(fh)
        if 'failure' in d or not np.isfinite(d.get('achieved_error', np.nan)):
            continue
        rows.append({
            'alpha': float(d.get('alpha', float('nan'))),
            'N': int(d['N']),
            'seed': int(d['seed']),
            'pred': float(d['predicted_lower_bound']),
            'err': float(d['achieved_error']),
            'ratio': float(d['ratio']) if np.isfinite(d['ratio']) else np.nan,
        })
    return pd.DataFrame(rows)


def alpha_phase_diagram(df: pd.DataFrame, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax_h, ax_m = axes
    pivot = df.dropna(subset=['ratio']).groupby(['alpha', 'N'])['ratio'].median().reset_index()
    H = pivot.pivot(index='alpha', columns='N', values='ratio')
    H = H.sort_index()
    im = ax_h.imshow(np.log10(H.values + 1e-3), aspect='auto',
                      origin='lower', cmap=SEQUENTIAL_CMAP,
                      extent=[-0.5, len(H.columns) - 0.5,
                              H.index.min(), H.index.max()])
    ax_h.set_xlabel(r'state dimension $N$')
    ax_h.set_ylabel(r'mixing $\alpha$ (smooth $\to$ retrieval)')
    ax_h.set_xticks(range(len(H.columns)))
    ax_h.set_xticklabels([str(int(c)) for c in H.columns])
    ax_h.set_title(r'(a) median $\log_{10}$(ratio) over seeds')
    cb = plt.colorbar(im, ax=ax_h, fraction=0.04, pad=0.04)
    cb.set_label(r'$\log_{10}(\mathrm{trained\ err}/s_{N+1})$')

    for N, color in zip([16, 32, 64, 128], N_COLORS_4):
        d = df[df['N'] == N].dropna(subset=['ratio'])
        if d.empty:
            continue
        agg = d.groupby('alpha')['ratio'].agg(['median', lambda x: np.percentile(x, 25),
                                                 lambda x: np.percentile(x, 75)]).reset_index()
        agg.columns = ['alpha', 'median', 'lo', 'hi']
        ax_m.plot(agg['alpha'], agg['median'], '-o', color=color, lw=2, markersize=4,
                  label=f'$N={N}$')
        ax_m.fill_between(agg['alpha'], agg['lo'], agg['hi'], color=color, alpha=0.18)
    ax_m.set_yscale('log')
    ax_m.axhline(1.0, color='k', lw=1, linestyle=':')
    ax_m.set_xlabel(r'mixing $\alpha$ (0 = smooth, 1 = retrieval)')
    ax_m.set_ylabel(r'median ratio = trained err / $s_{N+1}$')
    ax_m.set_title(r'(b) median ratio vs. $\alpha$')
    ax_m.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax_m.grid(True, which='both', alpha=0.25)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def load_e6(glob_pat: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(glob_pat)):
        with open(f) as fh:
            d = json.load(fh)
        if 'failure' in d or not np.isfinite(d.get('achieved_error', np.nan)):
            continue
        base = os.path.basename(f).replace('.json', '')
        rows.append({
            'tag': base.rsplit('_s', 1)[0],
            'init_scale': float(d.get('init_scale', 1.0)),
            'lr': float(d['lr']),
            'steps': int(d['steps']),
            'seed': int(d['seed']),
            'pred': float(d['predicted_lower_bound']),
            'err': float(d['achieved_error']),
            'ratio': float(d['ratio']) if np.isfinite(d['ratio']) else np.nan,
            'final_loss': float(d.get('final_loss', np.nan)),
            'wall_s': float(d['wall_time_sec']),
        })
    return pd.DataFrame(rows)


def cliff_table(df: pd.DataFrame, out: str) -> None:
    if df.empty:
        return
    rows: list[str] = []
    rows.append("\\begin{tabular}{rrr rr}")
    rows.append("\\toprule")
    rows.append("init scale & lr & steps & median trained err & median final loss \\\\")
    rows.append("\\midrule")
    for tag, grp in df.groupby('tag'):
        rows.append(
            f"{grp['init_scale'].iloc[0]:.2f} & "
            f"{grp['lr'].iloc[0]:.0e} & "
            f"{grp['steps'].iloc[0]} & "
            f"{grp['err'].median():.3e} & "
            f"{grp['final_loss'].median():.3e} \\\\"
        )
    rows.append("\\bottomrule")
    rows.append("\\end{tabular}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'wrote {out}  ({len(df)} runs aggregated)')


def load_e7(glob_pat: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(glob_pat)):
        with open(f) as fh:
            d = json.load(fh)
        if 'failure' in d or not np.isfinite(d.get('achieved_error', np.nan)):
            continue
        rows.append({
            'family': d['family'],
            'N': int(d['N']),
            'seed': int(d['seed']),
            'pred': float(d['predicted_lower_bound']),
            'err': float(d['achieved_error']),
            'ratio': float(d['ratio']) if np.isfinite(d['ratio']) else np.nan,
            'T': int(d['T']),
            'K_mem': int(d['K_mem']),
        })
    return pd.DataFrame(rows)


def large_size_plot(df: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for fam in df['family'].unique():
        d = df[df['family'] == fam].copy()
        if d.empty:
            continue
        agg = d.groupby('N').agg(err_mean=('err', 'median'),
                                   err_lo=('err', lambda x: np.percentile(x, 25)),
                                   err_hi=('err', lambda x: np.percentile(x, 75)),
                                   pred_med=('pred', 'median')).reset_index()
        c = FAMILY_COLORS.get(fam, 'k')
        T_ = int(d['T'].iloc[0])
        K_ = int(d['K_mem'].iloc[0])
        label = fam.replace('_', ' ') + f' ($T{{=}}{T_}$, $K{{=}}{K_}$)'
        ax.errorbar(agg['N'], agg['err_mean'],
                    yerr=[agg['err_mean'] - agg['err_lo'], agg['err_hi'] - agg['err_mean']],
                    fmt='-o', color=c, lw=2, markersize=5, label='trained ' + label)
        pred = agg['pred_med'].values
        mask = pred > 1e-15
        if mask.sum() > 1:
            ax.plot(agg['N'][mask], pred[mask], '--', color=c, lw=1.3, alpha=0.65,
                    label='predicted ' + label)
        ax.axvline(K_, color=c, lw=0.8, linestyle=':', alpha=0.5)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel(r'state dimension $N$')
    ax.set_ylabel(r'operator-norm error')
    ax.set_title(r'Larger problems: predicted vs. trained error at $K=128$')
    ax.grid(True, which='both', alpha=0.25)
    ax.legend(loc='lower left', fontsize=8.0, framealpha=0.9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def load_lm(glob_pat: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(glob_pat)):
        with open(f) as fh:
            obj = json.load(fh)
        recs = obj.get('records', [])
        for r in recs:
            spec = r['spectrum']
            sigma1 = float(spec[0])
            spec_arr = np.asarray(spec)
            ratios = spec_arr / max(sigma1, 1e-12)
            j_10 = int(np.searchsorted(-ratios, -0.1)) + 1
            j_01 = int(np.searchsorted(-ratios, -0.01)) + 1
            rows.append({
                'model': r['model'],
                'layer': r['layer'],
                'head': r['head'],
                'prompt_idx': r['prompt_idx'],
                'T': r['T'],
                'sigma1': sigma1,
                'j_10pct': j_10,
                'j_01pct': j_01,
                'coherence_median': r.get('coherence_median', float('nan')),
                'coherence_min': r.get('coherence_min', float('nan')),
                'spec5': float(spec[min(4, len(spec)-1)]) / max(sigma1, 1e-12),
                'spec10': float(spec[min(9, len(spec)-1)]) / max(sigma1, 1e-12),
                'spec20': float(spec[min(19, len(spec)-1)]) / max(sigma1, 1e-12),
            })
    return pd.DataFrame(rows)


def lm_plot(df: pd.DataFrame, out: str, models: list[str] | None = None) -> None:
    if models is None:
        models = sorted(df['model'].unique())
    n_models = len(models)
    fig, axes = plt.subplots(2, n_models, figsize=(5.5 * n_models, 7.0), squeeze=False)
    for col, m in enumerate(models):
        d = df[df['model'] == m]
        if d.empty:
            continue
        agg = d.groupby(['layer', 'head'])[['j_10pct', 'coherence_median']].median().reset_index()
        n_layer = int(agg['layer'].max() + 1)
        n_head = int(agg['head'].max() + 1)
        H = np.zeros((n_layer, n_head))
        for _, row in agg.iterrows():
            H[int(row['layer']), int(row['head'])] = row['j_10pct']
        ax = axes[0, col]
        im = ax.imshow(H, aspect='auto', cmap=HEATMAP_CMAP, origin='lower')
        ax.set_xlabel('head')
        ax.set_ylabel('layer')
        ax.set_title(f'{pretty_model(m)}: per-head effective rank\n($j$ such that $s_j \\leq 0.1 \\cdot s_1$)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        H2 = np.zeros((n_layer, n_head))
        for _, row in agg.iterrows():
            H2[int(row['layer']), int(row['head'])] = row['coherence_median']
        ax = axes[1, col]
        im = ax.imshow(H2, aspect='auto', cmap=HEATMAP_CMAP, origin='lower', vmin=0, vmax=1)
        ax.set_xlabel('head')
        ax.set_ylabel('layer')
        ax.set_title(f'{pretty_model(m)}: per-head cross-split coherence')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def lm_summary_plot(df: pd.DataFrame, out: str) -> None:
    from paper_style import MODEL_COLORS
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for ax, key, title, x_label in [
        (axes[0], 'j_10pct', r'effective rank to reach $0.1 \cdot s_1$',
         r'$j$ such that $s_j(A) \leq 0.1 \cdot s_1(A)$'),
        (axes[1], 'coherence_median', 'cross-split coherence (median principal-cos)',
         r'coherence $\in [0, 1]$'),
    ]:
        for m in sorted(df['model'].unique()):
            d = df[df['model'] == m]
            ax.hist(d[key].values, bins=30, alpha=0.5,
                    color=MODEL_COLORS.get(m, None),
                    label=pretty_model(m), density=True, edgecolor='none')
        ax.set_xlabel(x_label)
        ax.set_ylabel('density across heads x prompts')
        ax.set_title(title)
        ax.legend(loc='upper right')
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--e1-glob', default='results/e1/*.json')
    p.add_argument('--e5-glob', default='results/e5_alpha/*.json')
    p.add_argument('--e6-glob', default='results/e6_cliff/*.json')
    p.add_argument('--e7-glob', default='results/e7_large/*.json')
    p.add_argument('--lm-glob', default='results/e3_lm/*.json')
    p.add_argument('--lm-large-glob', default='results/e3_lm_large/*.json')
    args = p.parse_args()


    df_e5 = load_e5(args.e5_glob)
    if not df_e5.empty:
        df_e5.to_csv('results/e5_alpha.csv', index=False)
        alpha_phase_diagram(df_e5, 'figures/alpha_phase_diagram.pdf')

    df_e6 = load_e6(args.e6_glob)
    if not df_e6.empty:
        df_e6.to_csv('results/e6_cliff.csv', index=False)
        cliff_table(df_e6, 'tables/cliff_optimization.tex')

    df_e7 = load_e7(args.e7_glob)
    if not df_e7.empty:
        df_e7.to_csv('results/e7_large.csv', index=False)
        large_size_plot(df_e7, 'figures/large_size_scaling.pdf')

    df_lm = load_lm(args.lm_glob)
    if not df_lm.empty:
        df_lm.to_csv('results/e3_lm.csv', index=False)
        lm_plot(df_lm, 'figures/lm_attention_heatmap.pdf')
        df_lm_all = pd.concat([df_lm, load_lm(args.lm_large_glob)], ignore_index=True)
        lm_summary_plot(df_lm_all, 'figures/lm_attention_summary.pdf')


if __name__ == "__main__":
    main()
