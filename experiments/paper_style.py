from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt


WONG = [
    '#000000',
    '#E69F00',
    '#56B4E9',
    '#009E73',
    '#F0E442',
    '#0072B2',
    '#D55E00',
    '#CC79A7',
]


FAMILY_COLORS = {
    'smooth':          '#0072B2',
    'clustered':       '#E69F00',
    'retrieval':       '#009E73',
    'retrieval_clean': '#D55E00',
    'interp':          '#CC79A7',
}

MODEL_COLORS = {
    'gpt2':                    '#0072B2',
    'gpt2-medium':             '#56B4E9',
    'EleutherAI/pythia-160m':  '#D55E00',
    'EleutherAI/pythia-410m':  '#E69F00',
}

DV_COLORS = {
    1: '#0072B2',
    2: '#009E73',
    4: '#D55E00',
    8: '#CC79A7',
}

N_COLORS_4 = ['#0072B2', '#009E73', '#D55E00', '#CC79A7']


def apply_style() -> None:
    plt.rcdefaults()
    mpl.rcParams.update({
        'font.family':        'serif',
        'font.serif':         ['cmr10'],
        'mathtext.fontset':   'cm',
        'mathtext.rm':        'serif',
        'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False,
        'font.size':          10,
        'axes.titlesize':     10,
        'axes.labelsize':     10,
        'xtick.labelsize':    9,
        'ytick.labelsize':    9,
        'legend.fontsize':    8.5,
        'figure.titlesize':   11,
        'lines.linewidth':    1.6,
        'lines.markersize':   4.5,
        'patch.linewidth':    0.8,
        'axes.linewidth':     0.8,
        'axes.grid':          True,
        'grid.linewidth':     0.5,
        'grid.alpha':         0.25,
        'grid.linestyle':     '-',
        'xtick.major.width':  0.8,
        'ytick.major.width':  0.8,
        'xtick.major.size':   3.0,
        'ytick.major.size':   3.0,
        'xtick.direction':    'out',
        'ytick.direction':    'out',
        'pdf.fonttype':       42,
        'ps.fonttype':        42,
        'savefig.dpi':        200,
        'savefig.bbox':       'tight',
        'legend.frameon':     True,
        'legend.framealpha':  0.92,
        'legend.edgecolor':   '0.85',
        'legend.fancybox':    False,
        'axes.prop_cycle':    mpl.cycler(color=[WONG[i] for i in [5, 1, 3, 6, 7, 2, 0, 4]]),
    })


SEQUENTIAL_CMAP = 'cividis'
DIVERGING_CMAP  = 'RdBu_r'
HEATMAP_CMAP    = 'cividis'
