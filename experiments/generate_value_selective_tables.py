from __future__ import annotations
import glob
import json
import os
from collections import defaultdict

import numpy as np
from model_names import pretty_model


def load(pat: str) -> list[dict]:
    rows = []
    for f in glob.glob(pat):
        try:
            d = json.load(open(f))
            rows.append(d)
        except (json.JSONDecodeError, OSError):
            pass
    return rows


def fmt(x: float) -> str:
    if not np.isfinite(x):
        return r'\textbf{nan}'
    if abs(x) >= 1e3:
        mant, exp = f'{x:.2e}'.split('e')
        return f'${mant}\\times10^{{{int(exp)}}}$'
    if abs(x) >= 1.0:
        return f'${x:.2f}$'
    return f'${x:.3f}$'


def make_value_selective_table(out_path: str):
    rows = [r for r in load('results/mamba_sweep/*.json') if r.get('seed') in (0, 1)]
    failed = [r for r in rows if r.get('failure')]
    if failed:
        print(f'skipping {len(failed)}/{len(rows)} value-selective runs with a failure')
    rows = [r for r in rows if not r.get('failure')]
    rows_v = [r for r in load('results/e1/*.json') if r.get('seed') in (0, 1) and
              r.get('family') in ['retrieval', 'retrieval_clean', 'smooth', 'interp']]
    fams = ['retrieval', 'retrieval_clean', 'interp', 'smooth']
    Ns = [4, 8, 16, 32, 64]

    lines = [r'\begin{tabular}{llrrrr}',
             r'\toprule',
             r'family & $N$ & \texttt{ValueLinearSSM} & \texttt{ValueSelectiveSSM} & \begin{tabular}[b]{@{}r@{}}\texttt{Shared}\\\texttt{ValueSelectiveSSM}\end{tabular} & violations \\',
             r'\midrule']
    def ratio_s(xs):
        if not xs or any(r['predicted_lower_bound'] == 0 for r in xs):
            return '---'
        return fmt(np.median([r['ratio'] for r in xs]))

    for fam in fams:
        for j, N in enumerate(Ns):
            v = [r for r in rows_v if r.get('family') == fam and r.get('N') == N]
            m1 = [r for r in rows if r.get('family') == fam and r.get('N') == N and r.get('model_type') == 'mamba1']
            m2 = [r for r in rows if r.get('family') == fam and r.get('N') == N and r.get('model_type') == 'mamba2']
            v_s, m1_s, m2_s = ratio_s(v), ratio_s(m1), ratio_s(m2)
            m1 = [r['ratio'] for r in m1]
            m2 = [r['ratio'] for r in m2]
            n_viol = sum(1 for x in (m1 + m2) if x < 1.0)
            n_total = len(m1) + len(m2)
            viol_s = f'{n_viol}/{n_total}' if n_total else '---'
            if j == 0:
                fam_s = '\\texttt{' + fam.replace('_', r'\_') + '}'
            else:
                fam_s = ''
            lines.append(f'{fam_s} & ${N}$ & {v_s} & {m1_s} & {m2_s} & {viol_s} \\\\')
        lines.append(r'\midrule')
    if lines[-1] == r'\midrule':
        lines.pop()
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'wrote {out_path}')


def make_lm_train_table(out_path: str):
    rows = load('results/lm_train/*.json')
    by_model = defaultdict(list)
    for r in rows:
        by_model[r['model_name']].append(r)
    lines = [r'\begin{tabular}{lrrrrr}',
             r'\toprule',
             r'Model & $n$ & $\widetilde{N}$ & ratio$_{\mathrm{med}}$ & ratio$_{p25}$ & ratio$_{\mathrm{min}}$ \\',
             r'\midrule']
    for m in ['gpt2', 'gpt2-medium', 'EleutherAI/pythia-160m', 'EleutherAI/pythia-410m']:
        rs = by_model.get(m, [])
        if not rs:
            continue
        ratios = np.array([r['ratio'] for r in rs])
        ns = np.array([r['N'] for r in rs])
        med_N = float(np.median(ns))
        med_r = float(np.median(ratios))
        p25_r = float(np.percentile(ratios, 25))
        min_r = float(ratios.min())
        m_s = pretty_model(m)
        lines.append(f'{m_s} & ${len(rs)}$ & ${med_N:g}$ & {fmt(med_r)} & {fmt(p25_r)} & {fmt(min_r)} \\\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'wrote {out_path}')


if __name__ == '__main__':
    os.makedirs('../../paper/tables', exist_ok=True)
    make_value_selective_table('../../paper/tables/value_selective_sweep.tex')
    make_lm_train_table('../../paper/tables/lm_train.tex')
