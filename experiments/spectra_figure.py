from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paper_style import apply_style, FAMILY_COLORS

apply_style()

from spectrum import build_target, semiseparable_spectrum

FAMILIES = [
    ('smooth',          dict(K_mem=64, d=8, T=512),  FAMILY_COLORS['smooth'],          'smooth'),
    ('clustered',       dict(K_mem=64, d=8, T=512),  FAMILY_COLORS['clustered'],       'clustered'),
    ('retrieval',       dict(K_mem=64, d=8, T=512),  FAMILY_COLORS['retrieval'],       'retrieval'),
    ('retrieval_clean', dict(K_mem=64, d=64, T=128), FAMILY_COLORS['retrieval_clean'], 'retrieval (clean)'),
    ('interp',          dict(K_mem=64, d=8, T=512),  FAMILY_COLORS['interp'],          'interp'),
]


def main():
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    for fam, kw, color, pretty in FAMILIES:
        n_top = 200
        spectra = []
        for seed in range(3):
            _, _, A = build_target(fam, seed=seed, **kw)
            s = semiseparable_spectrum(A, n_top=n_top)
            spectra.append(s)
        s_med = np.median(np.stack(spectra), axis=0)
        s_med = s_med / max(s_med[0], 1e-12)
        idx = np.arange(1, len(s_med) + 1)
        ax.plot(idx, s_med, '-', color=color, lw=2, label=pretty)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel(r'singular value index $j$')
    ax.set_ylabel(r'$s_j(A) / s_1(A)$')
    ax.set_title('Semiseparable spectrum of synthetic targets')
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, which='both', alpha=0.25)
    ax.set_xlim(1, 200)
    ax.set_ylim(1e-8, 2.0)
    ax.axhline(1.2e-7, color='gray', linestyle=':', lw=0.8, alpha=0.5)
    ax.text(1.5, 1.6e-7, r'float32 rel.\ prec.\ floor', fontsize=7, color='gray')
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/spectra.pdf', bbox_inches='tight')
    plt.close()
    print('wrote figures/spectra.pdf')


if __name__ == '__main__':
    main()
