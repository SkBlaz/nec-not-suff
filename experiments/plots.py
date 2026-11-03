from __future__ import annotations
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paper_style import apply_style, FAMILY_COLORS, N_COLORS_4, WONG

apply_style()


FAMILY_PRETTY = {
    'smooth': 'smooth',
    'clustered': 'clustered',
    'retrieval': 'retrieval',
    'retrieval_clean': 'retrieval (clean)',
    'interp': 'interp',
}


def load(glob_pat: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(glob_pat)):
        with open(f) as fh:
            d = json.load(fh)
        if 'failure' in d:
            continue
        if d.get('status') not in (None, 'completed'):
            continue
        if not np.isfinite(d.get('final_loss', np.nan)):
            continue
        if not np.isfinite(d.get('achieved_error', np.nan)):
            continue
        rows.append({
            'family': d['family'],
            'N': int(d['N']),
            'seed': int(d['seed']),
            'pred': float(d['predicted_lower_bound']),
            'err': float(d['achieved_error']),
            'ratio': float(d['ratio']) if np.isfinite(d['ratio']) else np.nan,
            'wall_s': float(d['wall_time_sec']),
            'final_loss': float(d.get('final_loss', np.nan)),
            'd_v': int(d['d_v']),
            'T': int(d['T']),
            'K_mem': int(d.get('K_mem', 64)),
        })
    return pd.DataFrame(rows)


def aggregate_to_csv(df: pd.DataFrame, out: str) -> None:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)


def phase_transition_plot(df: pd.DataFrame, out: str) -> None:
    def agg_family(fam: str) -> pd.DataFrame:
        d = df[df['family'] == fam].copy()
        return d.groupby('N').agg(
            err_mean=('err', 'mean'),
            err_sem=('err', lambda x: x.std() / max(np.sqrt(len(x)), 1)),
            pred_med=('pred', 'median'),
            ratio_med=('ratio', 'median'),
        ).reset_index().sort_values('N')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.25), sharey=False)
    ax = axes[0]
    agg = agg_family('retrieval_clean')
    Ns = agg['N'].to_numpy()
    err = agg['err_mean'].to_numpy()
    sem = agg['err_sem'].to_numpy()
    pred = agg['pred_med'].to_numpy()
    mask = pred > 1e-15
    train_color = WONG[5]
    bound_color = WONG[1]
    left_keep = Ns <= 64
    train_handle = ax.errorbar(Ns[left_keep], err[left_keep], yerr=1.96 * sem[left_keep],
                               fmt='-o', color=train_color, lw=2.0, markersize=4.3,
                               capsize=2.0, label="Trained Error")
    bound_handle = ax.plot(Ns[mask], pred[mask], '--o', color=bound_color, lw=1.6,
                           markersize=3.5, label=r"Predicted $s_{N+1}$ Bound")[0]
    tight_mask = mask & left_keep
    ax.fill_between(Ns[tight_mask], pred[tight_mask], err[tight_mask], color=bound_color, alpha=0.18)
    ax.axvline(64, color="black", lw=0.9, ls=":")
    ax.text(61.5, 1.31, r"$N=K$", fontsize=7.5, rotation=90, va="top", ha="right")
    ax.set_xscale('log', base=2)
    ax.set_xlim(7, 90)
    ax.set_ylim(0.88, 1.34)
    ax.set_xlabel(r"state dimension $N$")
    ax.set_ylabel("operator-norm error")
    ax.grid(True, which='both', alpha=0.22)
    ax.set_title("Clean retrieval: the bound is tight", fontsize=9)

    ax = axes[1]
    agg = agg_family('smooth')
    Ns = agg['N'].to_numpy()
    err = agg['err_mean'].to_numpy()
    sem = agg['err_sem'].to_numpy()
    pred = agg['pred_med'].to_numpy()
    ratio = agg['ratio_med'].to_numpy()
    mask = pred > 1e-15
    smooth_color = train_color
    ax.errorbar(Ns, err, yerr=1.96 * sem, fmt='-o', color=smooth_color,
                lw=2.0, markersize=4.3, capsize=2.0)
    ax.plot(Ns[mask], pred[mask], '--o', color=bound_color, lw=1.6,
            markersize=3.5)
    ax.fill_between(Ns[mask], pred[mask], err[mask], color=bound_color, alpha=0.28)
    for arrow_x, idx in [(64, 3), (128, 4)]:
        ax.annotate(
            "",
            xy=(arrow_x, err[idx]),
            xytext=(arrow_x, max(pred[idx], 1e-7)),
            arrowprops=dict(arrowstyle="<->", color=WONG[1], lw=0.9),
        )
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlim(7, 600)
    ax.set_ylim(1e-7, 1.5)
    ax.set_xlabel(r"state dimension $N$")
    ax.set_ylabel("operator-norm error")
    ax.grid(True, which='both', alpha=0.22)
    ax.set_title("Smooth attention: the bound is loose", fontsize=9)

    fig.legend(
        [train_handle.lines[0], bound_handle],
        ["Trained Error", r"Predicted $s_{N+1}$ Bound"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=2,
        fontsize=7.5,
        framealpha=0.95,
    )
    fig.text(
        0.15, 0.045,
        r"$\bullet$ Bound is tight to within $1$--$2\times$." "\n"
        r"$\bullet$ Rank cliff at $N=K$.",
        ha="left",
        va="bottom",
        fontsize=7.5,
    )
    fig.text(
        0.58, 0.045,
        r"$\bullet$ Trained error plateaus." "\n"
        r"$\bullet$ Lower bound is loose by $10^2$--$10^7$.",
        ha="left",
        va="bottom",
        fontsize=7.5,
    )
    fig.tight_layout(rect=[0, 0.14, 1, 0.84])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def kdv_scaling_plot(df_per: pd.DataFrame, df_shared: pd.DataFrame | None,
                     out: str, K_mem: int = 24) -> None:
    n_panels = 2 if df_shared is not None and not df_shared.empty else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(2.25 * n_panels, 1.7),
                             squeeze=False)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.32, top=0.83, wspace=0.24)
    palette = N_COLORS_4

    def plot_collapse(ax, df, K_mem, *, show_ylabel: bool):
        for i, dv in enumerate(sorted(df['d_v'].unique())):
            d = df[df['d_v'] == dv].copy()
            if d.empty:
                continue
            agg = d.groupby('N').agg(err_mean=('err', 'median'),
                                      err_lo=('err', lambda x: np.percentile(x, 25)),
                                      err_hi=('err', lambda x: np.percentile(x, 75))).reset_index()
            x = agg['N'].values / (K_mem * dv)
            ax.plot(x, agg['err_mean'].values, '-o', color=palette[i % len(palette)],
                    label=f'$d_v={dv}$', lw=1.25, markersize=2.8)
            ax.fill_between(x, agg['err_lo'].values, agg['err_hi'].values,
                            color=palette[i % len(palette)], alpha=0.18)
        ax.axvline(1.0, color='k', lw=0.8, linestyle=':')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$N/(K d_v)$', fontsize=7.5, labelpad=1.5)
        ax.set_ylabel('operator error' if show_ylabel else '', fontsize=7.5, labelpad=1.5)
        ax.tick_params(axis='both', which='major', labelsize=6.5, pad=1.5)
        ax.tick_params(axis='both', which='minor', labelsize=6.0, pad=1.0)
        ax.grid(True, which='both', alpha=0.22, linewidth=0.5)

    plot_collapse(axes[0, 0], df_per, K_mem, show_ylabel=True)
    axes[0, 0].set_title(r'(a) per-channel: $N_c\!\approx\!K$', fontsize=7.5, pad=2)
    if n_panels == 2:
        plot_collapse(axes[0, 1], df_shared, K_mem, show_ylabel=False)
        axes[0, 1].set_title(r'(b) shared: $N_{\mathrm{total}}\!\approx\!Kd_v$',
                             fontsize=7.5, pad=2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.02),
               ncol=min(4, len(handles)), fontsize=6.5, frameon=False,
               handlelength=1.2, columnspacing=0.8)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f'wrote {out}')


def effective_state_table(df_e1: pd.DataFrame, out: str) -> None:
    rows: list[str] = []
    rows.append("\\begin{tabular}{l rrr rrr}")
    rows.append("\\toprule")
    rows.append("Family & \\multicolumn{3}{c}{Trained $N$ for error/$\\widehat s_1 \\le$} & \\multicolumn{3}{c}{Predicted $N$ for $s_{N+1}/\\widehat s_1 \\le$} \\\\")
    rows.append(" & 0.5 & 0.1 & 0.01 & 0.5 & 0.1 & 0.01 \\\\")
    rows.append("\\midrule")
    for fam in sorted(df_e1['family'].unique()):
        d = df_e1[df_e1['family'] == fam].copy()
        if d.empty:
            continue
        from spectrum import build_target, semiseparable_spectrum
        s1s = []
        kw = dict(K_mem=int(d['K_mem'].iloc[0]), d=8 if fam != 'retrieval_clean' else 64,
                  T=int(d['T'].iloc[0]))
        for seed in d['seed'].unique():
            _, _, A = build_target(fam, seed=int(seed), **kw)
            s = semiseparable_spectrum(A, n_top=2)
            s1s.append(s[0])
        sigma1 = float(np.median(s1s))
        agg = d.groupby('N').agg(err_mean=('err', 'mean'),
                                 pred_med=('pred', 'median')).reset_index().sort_values('N')
        thrs = [0.5, 0.1, 0.01]
        trained_ns = []
        pred_ns = []
        for thr in thrs:
            ts = sigma1 * thr
            tr = agg[agg['err_mean'] <= ts]
            pr = agg[agg['pred_med'] <= ts]
            trained_ns.append(int(tr['N'].min()) if not tr.empty else None)
            pred_ns.append(int(pr['N'].min()) if not pr.empty else None)
        def cell(x):
            return '$>512$' if x is None else str(x)
        nl = '\\\\'
        underscore = '\\_'
        fam_safe = fam.replace('_', underscore)
        rows.append(
            fam_safe + ' & '
            + cell(trained_ns[0]) + ' & ' + cell(trained_ns[1]) + ' & ' + cell(trained_ns[2]) + ' & '
            + cell(pred_ns[0]) + ' & ' + cell(pred_ns[1]) + ' & ' + cell(pred_ns[2]) + ' ' + nl
        )
    rows.append("\\bottomrule")
    rows.append("\\end{tabular}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'wrote {out}')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--e1-glob', default='results/e1/*.json')
    p.add_argument('--e2-glob', default='results/e2/*.json')
    p.add_argument('--e2-shared-glob', default='results/e2_shared/*.json')
    p.add_argument('--K_mem-e2', type=int, default=24)
    args = p.parse_args()
    df_e1 = load(args.e1_glob)
    df_e2 = load(args.e2_glob)
    df_e2_shared = load(args.e2_shared_glob)
    if not df_e1.empty:
        aggregate_to_csv(df_e1, 'results/e1.csv')
        phase_transition_plot(df_e1, 'figures/phase_transition.pdf')
        effective_state_table(df_e1, 'tables/effective_state.tex')
    if not df_e2.empty:
        aggregate_to_csv(df_e2, 'results/e2.csv')
        kdv_scaling_plot(df_e2, df_e2_shared if not df_e2_shared.empty else None,
                         'figures/kdv_scaling.pdf', K_mem=args.K_mem_e2)
    parts = []
    if not df_e1.empty:
        parts.append(df_e1.assign(exp='e1'))
    if not df_e2.empty:
        parts.append(df_e2.assign(exp='e2'))
    if not df_e2_shared.empty:
        parts.append(df_e2_shared.assign(exp='e2_shared'))
    if parts:
        all_df = pd.concat(parts, ignore_index=True)
        aggregate_to_csv(all_df, 'results/all.csv')
        print(f'aggregated {len(all_df)} runs to results/all.csv')


if __name__ == "__main__":
    main()
