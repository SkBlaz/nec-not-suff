import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict


PARSE_RE = re.compile(
    r'seed=(?P<seed>\d+)\s+N=(?P<N>\d+)\s+full=(?P<full>\d+\.\d+)\s+'
    r'prop=(?P<prop>\d+\.\d+)\s+unif=(?P<unif>\d+\.\d+)\s+gap=(?P<gap>[+-]?\d+\.\d+)',
)


def from_logs(log_dir: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(log_dir, 'seed*.log'))):
        with open(path) as f:
            for line in f:
                m = PARSE_RE.search(line)
                if not m:
                    continue
                rows.append(dict(
                    seed=int(m.group('seed')),
                    N=int(m.group('N')),
                    ppl_full=float(m.group('full')),
                    ppl_prop=float(m.group('prop')),
                    ppl_unif=float(m.group('unif')),
                    gap_close=float(m.group('gap')),
                ))
    return rows


def from_jsons(json_dir: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(json_dir, 'seed*', '*_curve_seeds.json'))):
        with open(path) as f:
            doc = json.load(f)
        for seed_recs in doc['per_seed_records']:
            for r in seed_recs:
                rows.append(dict(
                    seed=int(r['seed']),
                    N=int(r['uniform_N']),
                    ppl_full=float(r['ppl_full']),
                    ppl_prop=float(r['ppl_prop']),
                    ppl_unif=float(r['ppl_unif']),
                    gap_close=float('nan') if r['gap_close'] is None else float(r['gap_close']),
                    total=int(r.get('total', 0)),
                ))
    return rows


def aggregate_by_N(rows):
    by_N = defaultdict(list)
    for r in rows:
        by_N[r['N']].append(r)
    out = []
    for N in sorted(by_N):
        per = by_N[N]
        per = [r for r in per if all(math.isfinite(r[k]) for k in ['ppl_prop', 'ppl_unif', 'ppl_full', 'gap_close'])]
        pp = [r['ppl_prop'] for r in per]
        pu = [r['ppl_unif'] for r in per]
        pf = [r['ppl_full'] for r in per]
        gc = [r['gap_close'] for r in per]
        seeds = [r['seed'] for r in per]
        n = len(per)
        if n == 0:
            continue

        def mean_std(xs):
            if not xs:
                return 0.0, 0.0
            mu = sum(xs) / len(xs)
            if len(xs) > 1:
                sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
            else:
                sd = 0.0
            return mu, sd

        prop_mu, prop_sd = mean_std(pp)
        unif_mu, unif_sd = mean_std(pu)
        full_mu, full_sd = mean_std(pf)
        gc_mu, gc_sd = mean_std(gc)
        delta = prop_mu - unif_mu
        sign_pos = sum(1 for g in gc if g > 0)
        out.append(dict(
            N=N, total_state=next((int(r['total']) for r in per if r.get('total')), None),
            n_seeds=n, seeds=seeds,
            ppl_full_mean=full_mu, ppl_full_std=full_sd,
            ppl_prop_mean=prop_mu, ppl_prop_std=prop_sd,
            ppl_unif_mean=unif_mu, ppl_unif_std=unif_sd,
            gap_close_mean=gc_mu, gap_close_std=gc_sd,
            delta_mean=delta,
            sign_pos=sign_pos, sign_neg=n - sign_pos,
            per_seed_gap=gc, per_seed_prop=pp, per_seed_unif=pu,
        ))
    return out


def write_tex(summary, out_path, n_heads: int | None = None):
    rows = []
    rows.append(r'\begin{tabular}{rrrrrrrrr}')
    rows.append(r'\toprule')
    rows.append(r'$N$ & $S$ & seeds & PPL full & PPL prop & PPL unif & $\Delta$PPL & gap-close & sign \\')
    rows.append(r'\midrule')
    for s in summary:
        N = s['N']
        S = s.get('total_state')
        if S is None:
            if n_heads is None:
                raise ValueError('total_state missing; pass --n_heads for log-only aggregation')
            S = N * n_heads
        sign_str = f"{s['sign_pos']}/{s['n_seeds']}"
        gc_mu, gc_sd = s['gap_close_mean'], s['gap_close_std']
        gc_str = f"${gc_mu*100:+.1f}\\!\\pm\\!{gc_sd*100:.1f}\\%$"
        prop_str = f"${s['ppl_prop_mean']:.2f}\\!\\pm\\!{s['ppl_prop_std']:.2f}$"
        unif_str = f"${s['ppl_unif_mean']:.2f}\\!\\pm\\!{s['ppl_unif_std']:.2f}$"
        full_str = f"${s['ppl_full_mean']:.2f}\\!\\pm\\!{s['ppl_full_std']:.2f}$"
        delta = s['delta_mean']
        delta_str = f"${delta:+.2f}$"
        rows.append(
            f"${N}$ & ${S}$ & ${s['n_seeds']}$ & {full_str} & {prop_str} & {unif_str} "
            f"& {delta_str} & {gc_str} & ${sign_str}$ \\\\",
        )
    rows.append(r'\bottomrule')
    rows.append(r'\end{tabular}')
    with open(out_path, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'wrote {out_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log_dir', default='logs/p1_seeds')
    p.add_argument('--json_dir', default='results/p1_seeds_per')
    p.add_argument('--out_tex', default='../../paper/tables/p1_seeds_l0_body.tex')
    p.add_argument('--out_json', default='results/p1_seeds_per/aggregated.json')
    p.add_argument('--n_heads', type=int, default=None,
                   help='Head count; needed only when aggregating logs without total_state.')
    args = p.parse_args()

    rows = from_jsons(args.json_dir)
    if not rows:
        print('No JSON files found, falling back to log parsing...', file=sys.stderr)
        rows = from_logs(args.log_dir)
    if not rows:
        print('No data found.', file=sys.stderr)
        sys.exit(1)
    print(f'Aggregating {len(rows)} per-seed observations.')

    summary = aggregate_by_N(rows)
    for s in summary:
        print(
            f"N={s['N']:>2} (n={s['n_seeds']}, sign={s['sign_pos']}/{s['n_seeds']}): "
            f"full={s['ppl_full_mean']:.3f}\u00b1{s['ppl_full_std']:.3f}, "
            f"prop={s['ppl_prop_mean']:.3f}\u00b1{s['ppl_prop_std']:.3f}, "
            f"unif={s['ppl_unif_mean']:.3f}\u00b1{s['ppl_unif_std']:.3f}, "
            f"\u0394={s['delta_mean']:+.3f}, "
            f"gap={s['gap_close_mean']:+.3f}\u00b1{s['gap_close_std']:.3f}",
        )

    write_tex(summary, args.out_tex, n_heads=args.n_heads)
    os.makedirs(os.path.dirname(args.out_json) or '.', exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump(dict(rows=rows, summary=summary), f, indent=2)
    print(f'wrote {args.out_json}')


if __name__ == '__main__':
    main()
