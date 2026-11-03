from __future__ import annotations

import argparse
import json
import os

import numpy as np

from spectrum import build_target

E1_TARGET = dict(T=512, d=8, K_mem=64, R=4.0)


def split_block(A: np.ndarray, m: int) -> np.ndarray:
    return A[m + 1:, :m + 1]


def exact_spectrum(A: np.ndarray, n_top: int = 128) -> np.ndarray:
    T = A.shape[0]
    s = np.zeros(n_top)
    for m in range(T - 1):
        sig = np.linalg.svd(split_block(A, m), compute_uv=False)[:n_top]
        s[:sig.size] = np.maximum(s[:sig.size], sig)
    return s


def split_grid(T: int, k: int, L: int) -> list[int]:
    past = [(i * T) // (L + 1) for i in range(1, L + 1)]
    assert all(min(p, T - p) >= k for p in past), 'split outside M_k'
    return [p - 1 for p in past]


def common_memory_stats(A: np.ndarray, splits: list[int], k: int,
                        Ns: list[int]) -> dict:
    T = A.shape[0]
    bases, sig_k = [], []
    for m in splits:
        _, sig, Vt = np.linalg.svd(split_block(A, m), full_matrices=False)
        V = np.zeros((T, k))
        V[:m + 1, :] = Vt[:k].T
        bases.append(V)
        sig_k.append(float(sig[k - 1]))
    L = len(bases)
    G = sum(V @ V.T for V in bases)
    lam = np.sort(np.linalg.eigvalsh(G))[::-1]
    nu = max(float(np.linalg.norm(bases[a].T @ bases[b], 2))
             for a in range(L) for b in range(a + 1, L))
    alpha = min(sig_k)
    kappa = {N: float(min(1.0, lam[:N].sum() / (L * k))) for N in Ns}
    bound = {N: float(alpha * np.sqrt(max(0.0, 1.0 - kappa[N]))) for N in Ns}
    return dict(splits=splits, L=L, nu=nu, alpha=alpha, kappa=kappa, bound=bound)


def trained_error(e1_dir: str, family: str, N: int, seed: int) -> float:
    path = os.path.join(e1_dir, f'{family}_N{N}_s{seed}.json')
    with open(path) as f:
        return float(json.load(f)['achieved_error'])


def log_gap_closed(bound: float, s_next: float, trained: float) -> float:
    floor = max(bound, s_next)
    return float(np.log(floor / s_next) / np.log(trained / s_next))


def evaluate(families: list[str], seeds: list[int], Ns: list[int], L_main: int,
             L_alt: int, tau: float, e1_dir: str) -> dict:
    records = []
    for family in families:
        for seed in seeds:
            _, _, A = build_target(family, seed=seed, **E1_TARGET)
            s = exact_spectrum(A)
            s1 = float(s[0])
            r = int(np.flatnonzero(s / s1 <= tau)[0])
            main = common_memory_stats(A, split_grid(A.shape[0], r, L_main), r, Ns)
            alt = common_memory_stats(A, split_grid(A.shape[0], r, L_alt), r, Ns)
            per_N = {}
            for N in Ns:
                use_alt = alt['bound'][N] > main['bound'][N]
                best = alt if use_alt else main
                s_next, trained = float(s[N]), trained_error(e1_dir, family, N, seed)
                per_N[N] = dict(
                    kappa=best['kappa'][N], bound=best['bound'][N], grid_L=best['L'],
                    s_next=s_next, trained=trained,
                    log_gap_closed=log_gap_closed(best['bound'][N], s_next, trained))
            records.append(dict(
                family=family, seed=seed, s1=s1, r=r, j=r + 1,
                L_main=main['L'], splits_main=main['splits'], nu=main['nu'],
                alpha=main['alpha'], per_N={str(N): v for N, v in per_N.items()}))
    summary = []
    for family in families:
        recs = [x for x in records if x['family'] == family]
        rel = lambda key, N: [x['per_N'][str(N)][key] / x['s1'] for x in recs]
        summary.append(dict(
            family=family,
            r_values=sorted({x['r'] for x in recs}),
            nu=float(np.median([x['nu'] for x in recs])),
            alpha_rel=float(np.median([x['alpha'] / x['s1'] for x in recs])),
            per_N={str(N): dict(
                kappa=float(np.median([x['per_N'][str(N)]['kappa'] for x in recs])),
                bound_rel=float(np.median(rel('bound', N))),
                s_next_rel=float(np.median(rel('s_next', N))),
                trained_rel=float(np.median(rel('trained', N))),
                log_gap_closed=float(np.median(
                    [x['per_N'][str(N)]['log_gap_closed'] for x in recs])),
            ) for N in Ns}))
    return dict(protocol=dict(target=E1_TARGET, families=families, seeds=seeds, Ns=Ns,
                              L_main=L_main, L_alt=L_alt, tau=tau,
                              grid='past lengths floor(i*T/(L+1)), i=1..L',
                              scale='error quantities divided by exact s_1(A)'),
                summary=summary, records=records)


def sci(x: float) -> str:
    if x == 0:
        return '$0$'
    mant, exp = f'{x:.1e}'.split('e')
    return f'${mant}\\times10^{{{int(exp)}}}$'


def write_table(result: dict, out_tex: str) -> None:
    Ns = result['protocol']['Ns']
    lines = [r'\begin{tabular}{lrrrrrrrrr}', r'\toprule',
             r'family & $r_{0.1}$ & $\nu_k$ & $\alpha$ & $N$ & $\kappa_N$ & '
             r'bound & $s_{N+1}$ & trained & gap closed \\',
             r'\midrule']
    for i, fam in enumerate(result['summary']):
        rv = fam['r_values']
        r_str = f'{rv[0]}' if len(rv) == 1 else f'{rv[0]}--{rv[-1]}'
        for n_idx, N in enumerate(Ns):
            p = fam['per_N'][str(N)]
            head = (f'\\texttt{{{fam["family"]}}} & {r_str} & ${fam["nu"]:.2f}$ & '
                    f'${fam["alpha_rel"]:.3f}$') if n_idx == 0 else ' & & &'
            lines.append(f'{head} & ${N}$ & ${p["kappa"]:.2f}$ & {sci(p["bound_rel"])} & '
                         f'{sci(p["s_next_rel"])} & ${p["trained_rel"]:.2f}$ & '
                         f'${100 * p["log_gap_closed"]:.0f}\\%$ \\\\')
        if i < len(result['summary']) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    os.makedirs(os.path.dirname(out_tex) or '.', exist_ok=True)
    with open(out_tex, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main() -> None:
    p = argparse.ArgumentParser(description='Evaluate the common-memory subspace bound (Theorem 5) on E1 smooth/clustered targets.')
    p.add_argument('--families', default='smooth,clustered')
    p.add_argument('--seeds', default='0,1,2,3')
    p.add_argument('--Ns', default='8,16,32')
    p.add_argument('--L_main', type=int, default=8)
    p.add_argument('--L_alt', type=int, default=16)
    p.add_argument('--tau', type=float, default=0.1)
    p.add_argument('--e1_dir', default='results/e1')
    p.add_argument('--out_json', default='results/common_memory_bound.json')
    p.add_argument('--out_tex', default='../../paper/tables/common_memory_bound.tex')
    args = p.parse_args()

    result = evaluate(families=args.families.split(','),
                      seeds=[int(x) for x in args.seeds.split(',')],
                      Ns=[int(x) for x in args.Ns.split(',')],
                      L_main=args.L_main, L_alt=args.L_alt, tau=args.tau,
                      e1_dir=args.e1_dir)
    with open(args.out_json, 'w') as f:
        json.dump(result, f, indent=2)
    write_table(result, args.out_tex)
    print('wrote', args.out_json)
    print('wrote', args.out_tex)
    for fam in result['summary']:
        for N, v in fam['per_N'].items():
            print(f"{fam['family']:9s} N={N:>3s} nu={fam['nu']:.2f} "
                  f"alpha/s1={fam['alpha_rel']:.3f} kappa={v['kappa']:.2f} "
                  f"bound/s1={v['bound_rel']:.1e} s_N+1/s1={v['s_next_rel']:.1e} "
                  f"trained/s1={v['trained_rel']:.2f} gap={100 * v['log_gap_closed']:.0f}%")


if __name__ == '__main__':
    main()
