from __future__ import annotations
import argparse
import os
from sweep import run


def e5_alpha_jobs() -> list[list[str]]:
    jobs = []
    alphas = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    Ns = [16, 32, 64, 128]
    seeds = [0, 1, 2]
    for alpha in alphas:
        for N in Ns:
            for seed in seeds:
                tag = f"a{alpha:.3f}".replace('.', 'p')
                out = f'results/e5_alpha/{tag}_N{N}_s{seed}.json'
                if os.path.exists(out):
                    continue
                cmd = [
                    'python', 'train.py',
                    '--family', 'alpha',
                    '--alpha', str(alpha),
                    '--N', str(N),
                    '--seed', str(seed),
                    '--T', '512',
                    '--d', '8',
                    '--d_v', '4',
                    '--K_mem', '64',
                    '--steps', '5000',
                    '--out', out,
                    '--quiet',
                ]
                jobs.append(cmd)
    return jobs


def e7_large_jobs() -> list[list[str]]:
    jobs = []
    seeds = [0, 1, 2]
    for N in [16, 64, 128, 256, 512]:
        for seed in seeds:
            out = f'results/e7_large/retrieval_T1024_K128_N{N}_s{seed}.json'
            if os.path.exists(out):
                continue
            cmd = [
                'python', 'train.py',
                '--family', 'retrieval',
                '--N', str(N),
                '--seed', str(seed),
                '--T', '1024',
                '--d', '16',
                '--d_v', '4',
                '--K_mem', '128',
                '--steps', '6000',
                '--out', out,
                '--quiet',
            ]
            jobs.append(cmd)
    for N in [16, 64, 128, 256, 512]:
        for seed in seeds:
            out = f'results/e7_large/retrieval_clean_K128_N{N}_s{seed}.json'
            if os.path.exists(out):
                continue
            cmd = [
                'python', 'train.py',
                '--family', 'retrieval_clean',
                '--N', str(N),
                '--seed', str(seed),
                '--T', '256',
                '--d', '128',
                '--d_v', '4',
                '--K_mem', '128',
                '--steps', '5000',
                '--out', out,
                '--quiet',
            ]
            jobs.append(cmd)
    return jobs


def e6_cliff_jobs() -> list[list[str]]:
    jobs = []
    seeds = [0, 1, 2, 3, 4]
    configs = [
        (1.0,  3e-3, 30000),
        (1.0,  1e-3, 30000),
        (0.3,  1e-3, 30000),
        (0.3,  3e-4, 50000),
        (3.0,  1e-3, 30000),
        (1.0,  1e-3, 80000),
    ]
    for init_scale, lr, steps in configs:
        tag = f"init{init_scale:.2f}_lr{lr:.0e}_st{steps}".replace('+', '').replace('.', 'p')
        for seed in seeds:
            out = f'results/e6_cliff/{tag}_s{seed}.json'
            if os.path.exists(out):
                continue
            cmd = [
                'python', 'train.py',
                '--family', 'retrieval_clean',
                '--N', '64',
                '--seed', str(seed),
                '--T', '128',
                '--d', '64',
                '--d_v', '4',
                '--K_mem', '64',
                '--steps', str(steps),
                '--lr', str(lr),
                '--init_scale', str(init_scale),
                '--out', out,
                '--quiet',
            ]
            jobs.append(cmd)
    return jobs


def e8_e1_extra_seeds_jobs() -> list[list[str]]:
    jobs = []
    families = ['smooth', 'clustered', 'retrieval', 'retrieval_clean', 'interp']
    Ns = [8, 16, 32, 64, 128, 256, 512]
    extra_seeds = [3]
    for fam in families:
        for N in Ns:
            for seed in extra_seeds:
                out = f'results/e1/{fam}_N{N}_s{seed}.json'
                if os.path.exists(out):
                    continue
                extra: list[str] = []
                steps = '10000'
                if fam == 'retrieval_clean':
                    extra = ['--T', '128', '--d', '64', '--steps', '5000']
                else:
                    extra = ['--steps', steps]
                cmd = [
                    'python', 'train.py',
                    '--family', fam,
                    '--N', str(N),
                    '--seed', str(seed),
                    '--out', out,
                    '--quiet',
                ] + extra
                jobs.append(cmd)
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--exp', choices=['e5', 'e6', 'e7', 'e8', 'all'], required=True)
    p.add_argument('--gpus', default='0,1,2,3')
    args = p.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]
    builders = {
        'e5': e5_alpha_jobs,
        'e6': e6_cliff_jobs,
        'e7': e7_large_jobs,
        'e8': e8_e1_extra_seeds_jobs,
    }
    if args.exp == 'all':
        e7 = e7_large_jobs()
        e7_clean = [j for j in e7 if 'retrieval_clean' in ' '.join(j)]
        e7_full = [j for j in e7 if 'retrieval_clean' not in ' '.join(j)]
        jobs = (
            e5_alpha_jobs()
            + e7_clean
            + e6_cliff_jobs()
            + e7_full
            + e8_e1_extra_seeds_jobs()
        )
    else:
        jobs = builders[args.exp]()
    run(jobs, gpus=gpus, log_dir=f'logs/{args.exp}')


if __name__ == "__main__":
    main()
