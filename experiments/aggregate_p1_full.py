from __future__ import annotations
import csv
import glob
import json
import os

import numpy as np
from repro_utils import safe_gap_close


def load_records(in_dir: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(f'{in_dir}/EleutherAI*L*.json')):
        if 'budget' in p or 'hybrid' in p or 'curve' in p:
            continue
        d = json.load(open(p))
        if 'ppl_full' not in d:
            continue
        d['_family'] = 'pythia-160m'
        out.append(d)
    for p in sorted(glob.glob(f'{in_dir}/unsloth*L*.json')):
        if 'budget' in p or 'hybrid' in p or 'curve' in p:
            continue
        d = json.load(open(p))
        if 'ppl_full' not in d:
            continue
        d['_family'] = 'llama-3.2-1B'
        out.append(d)
    return out


def make_table(records: list[dict], out_tex: str) -> None:
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    rows = []
    for r in records:
        j = np.asarray(r['j_thr_layer'])
        spread = int(j.max() - j.min())
        prop_ppl = r.get('ppl_prop', np.nan)
        unif_ppl = r.get('ppl_uniform', r.get('ppl_unif', np.nan))
        full_ppl = r['ppl_full']
        S_prop = r.get('total_state_prop', r.get('total_state_predict', 0))
        S_unif = r.get('total_state_uniform', 0)
        rows.append(dict(
            family=r['_family'],
            layer=r['layer'],
            budget=r.get('uniform_N', None),
            j_min=int(j.min()),
            j_max=int(j.max()),
            spread=spread,
            S_prop=S_prop,
            S_unif=S_unif,
            ppl_full=full_ppl,
            ppl_prop=prop_ppl,
            ppl_unif=unif_ppl,
            gap_close=r.get('gap_close_prop_vs_unif',
                             r.get('gap_close_prop_vs_uniform_at_same_total',
                                    np.nan)),
        ))

    fam_groups: dict[str, list[dict]] = {}
    for row in rows:
        fam_groups.setdefault(row['family'], []).append(row)

    summary_lines = []
    print('\n=== Path-1 summary ===')
    for fam, rs in fam_groups.items():
        n = len(rs)
        valid = [r for r in rs if np.isfinite([r['ppl_prop'], r['ppl_unif'], r['ppl_full']]).all()]
        if valid:
            gains_pct = [safe_gap_close(r['ppl_unif'], r['ppl_prop'], r['ppl_full'])[0]
                         for r in valid]
            gains_pct = [g for g in gains_pct if np.isfinite(g)]
            ppl_gains = [r['ppl_unif'] - r['ppl_prop'] for r in valid]
            n_wins = sum(1 for g in ppl_gains if g > 0)
            print(f'{fam}: {n} cells, {len(valid)} finite')
            print(f'   prop beats unif: {n_wins}/{len(valid)}')
            print(f'   median PPL gain (positive = prop better): {np.median(ppl_gains):+.3f}')
            print(f'   mean PPL gain: {np.mean(ppl_gains):+.3f}')
            print(f'   max PPL gain (best cell): {np.max(ppl_gains):+.3f}')
            if gains_pct:
                print(f'   median gap-close fraction: {np.median(gains_pct):+.3f}')
                print(f'   mean gap-close fraction:   {np.mean(gains_pct):+.3f}')
            if gains_pct:
                summary_lines.append(
                    f'{fam}: {n_wins}/{len(valid)} prop wins; '
                    f'median gap-close {np.median(gains_pct):+.1%}; '
                    f'best PPL gain {np.max(ppl_gains):.2f}')
            else:
                summary_lines.append(
                    f'{fam}: {n_wins}/{len(valid)} prop wins; '
                    f'gap-close degenerate; best PPL gain {np.max(ppl_gains):.2f}')
    lines = [
        r'\begin{tabular}{llrrrrrrrrr}',
        r'\toprule',
        r'family & $\ell$ & $N$ & $j^{\min}$ & $j^{\max}$ & $S$ & PPL full & PPL prop & PPL unif & $\Delta$prop-unif & gap-close \\',
        r'\midrule',
    ]
    sort_key = lambda r: (r['family'], r['layer'], r['budget'] or 0)
    for r in sorted(rows, key=sort_key):
        if not np.isfinite([r['ppl_prop'], r['ppl_unif'], r['ppl_full']]).all():
            continue
        delta = r['ppl_prop'] - r['ppl_unif']
        gap, gap_status = safe_gap_close(r['ppl_unif'], r['ppl_prop'], r['ppl_full'], min_denominator=0.1)
        if gap_status != 'ok':
            gain_str = '$\\sim\\!\\!0$'
        else:
            gain_pct = max(-1.0, min(1.0, gap))
            gain_str = f'${100 * gain_pct:+.1f}\\%$'
        N = str(r['budget']) if r['budget'] is not None else r'\textemdash'
        lines.append(
            f"{r['family']} & {r['layer']} & {N} & {r['j_min']} & {r['j_max']} & "
            f"{r['S_prop']} & {r['ppl_full']:.2f} & {r['ppl_prop']:.2f} & "
            f"{r['ppl_unif']:.2f} & ${delta:+.2f}$ & {gain_str} \\\\"
        )
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    with open(out_tex, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {out_tex}')

    return rows


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: f'{v:.4f}' if isinstance(v, float) else v
                         for k, v in r.items()})


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--in_dir', default='results/p1_predict_verify')
    p.add_argument('--out_tex', default='tables/p1_full.tex')
    p.add_argument('--out_csv', default='results/p1_predict_verify/p1_full.csv')
    args = p.parse_args()
    records = load_records(args.in_dir)
    print(f'Loaded {len(records)} records')
    rows = make_table(records, args.out_tex)
    write_csv(rows, args.out_csv)
    print(f'Wrote {args.out_csv}')


if __name__ == '__main__':
    main()
