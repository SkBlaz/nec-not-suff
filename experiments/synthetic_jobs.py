from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())

SMOKE_STEPS = '20'


def _job(cmd: list[str], out: str, exp: str) -> dict:
    log = f"logs/{exp}/{os.path.splitext(os.path.basename(out))[0]}.log"
    return {'cmd': cmd, 'log': log, 'out': out}


def _out_of(cmd: list[str]) -> str:
    return cmd[cmd.index('--out') + 1]


def _set(cmd: list[str], flag: str, value: str) -> list[str]:
    cmd = list(cmd)
    if flag in cmd:
        cmd[cmd.index(flag) + 1] = value
    else:
        cmd += [flag, value]
    return cmd


def _arg(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def _quiet_import(path: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(path)


def _from_jsonl_builder(script: str, jsonl: str) -> list[list[str]]:
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(script, run_name='__main__')
    with open(jsonl) as f:
        cmds = [json.loads(line)['cmd'] for line in f if line.strip()]
    os.remove(jsonl)
    return cmds


def cmds_e1() -> list[list[str]]:
    import sweep
    import sweep_extended
    cmds = sweep.e1_jobs() + sweep_extended.e8_e1_extra_seeds_jobs()
    for N in [8, 16, 32, 64, 128, 256]:
        out = f'results/e1/smooth_N{N}_s4.json'
        if not os.path.exists(out):
            cmds.append(['python', 'train.py', '--family', 'smooth', '--N', str(N),
                         '--seed', '4', '--out', out, '--quiet', '--steps', '10000'])
    return cmds


def cmds_e2() -> list[list[str]]:
    import sweep
    return sweep.e2_jobs()


def cmds_e2_shared() -> list[list[str]]:
    return _quiet_import('e2_shared_sweep.py')['JOBS']


def cmds_e2_dv16() -> list[list[str]]:
    return _quiet_import('e2_dv16_sweep.py')['JOBS']


def cmds_e2_dv8_retry() -> list[list[str]]:
    cmds = []
    for N, lr, init_scale, steps in [('192', '1e-3', '0.1', '30000'), ('192', '1e-3', '0.5', '30000'),
                                     ('192', '3e-4', '0.1', '30000'), ('192', '3e-3', '0.1', '30000')]:
        for seed in ['0', '1', '2']:
            out = f'results/e2_dv8_retry/N{N}_lr{lr}_init{init_scale}_steps{steps}_s{seed}.json'
            if os.path.exists(out):
                continue
            cmds.append(['python', '-u', 'train.py', '--family', 'retrieval_clean', '--N', N,
                         '--seed', seed, '--T', '48', '--d', '24', '--d_v', '8', '--K_mem', '24',
                         '--steps', steps, '--lr', lr, '--init_scale', init_scale,
                         '--model', 'shared_state', '--out', out])
    return cmds


def cmds_e5() -> list[list[str]]:
    import sweep_extended
    return sweep_extended.e5_alpha_jobs()


def cmds_e6() -> list[list[str]]:
    import sweep_extended
    return sweep_extended.e6_cliff_jobs()


def cmds_e7() -> list[list[str]]:
    import sweep_extended
    return sweep_extended.e7_large_jobs()


def cmds_sai_e6() -> list[list[str]]:
    cmds = []
    for seed in range(4):
        out = f'results/sai_e6/retrieval_clean_N64_s{seed}.json'
        if os.path.exists(out):
            continue
        cmds.append(['python', 'train.py', '--family', 'retrieval_clean', '--N', '64',
                     '--seed', str(seed), '--T', '128', '--d', '64', '--steps', '5000',
                     '--init', 'sai_readout', '--out', out, '--quiet'])
    return cmds


def cmds_opnorm() -> list[list[str]]:
    cmds = []
    for fam in ['retrieval', 'retrieval_clean', 'interp']:
        for N in [8, 16, 32]:
            for seed in range(4):
                out = f'results/validate_op_norm/{fam}_N{N}_s{seed}.json'
                if os.path.exists(out):
                    continue
                cmds.append(['python', '-u', 'validate_op_norm_one.py', '--family', fam,
                             '--N', str(N), '--seed', str(seed), '--out', out])
    return cmds


def cmds_e9_value_selective() -> list[list[str]]:
    cmds = []
    for fam in ['retrieval', 'retrieval_clean', 'smooth', 'interp']:
        T = '128' if fam == 'retrieval_clean' else '512'
        for N in [4, 8, 16, 32, 64]:
            for arch in ['mamba1', 'mamba2']:
                for seed in [0, 1]:
                    out = f'results/mamba_sweep/{fam}_{arch}_N{N}_s{seed}.json'
                    if os.path.exists(out):
                        continue
                    cmds.append(['python', '-u', 'train_mamba.py', '--family', fam, '--N', str(N),
                                 '--seed', str(seed), '--T', T, '--d', '8', '--d_v', '4',
                                 '--K_mem', '64', '--model', arch, '--steps', '8000',
                                 '--batch', '32', '--chunk', '8', '--out', out, '--quiet'])
    return cmds


def cmds_e10_adversarial() -> list[list[str]]:
    return _from_jsonl_builder('build_e11_jobs.py', 'e11_jobs.jsonl')


def cmds_e10_retry() -> list[list[str]]:
    return [_set(c, '--lr', '1e-3') for c in cmds_e10_adversarial()]


def cmds_e15_coherence() -> list[list[str]]:
    return _from_jsonl_builder('build_e15_jobs.py', 'e15_jobs.jsonl')


BUILDERS = {
    'e1': cmds_e1, 'e2': cmds_e2, 'e2_shared': cmds_e2_shared, 'e2_dv8_retry': cmds_e2_dv8_retry,
    'e2_dv16': cmds_e2_dv16, 'e5': cmds_e5, 'e6': cmds_e6, 'e7': cmds_e7, 'sai_e6': cmds_sai_e6,
    'opnorm': cmds_opnorm, 'e9_value_selective': cmds_e9_value_selective,
    'e10_adversarial': cmds_e10_adversarial, 'e10_retry': cmds_e10_retry,
    'e15_coherence': cmds_e15_coherence,
}


SMOKE_GRIDS = {
    'e1': lambda c: (_arg(c, '--family') in ('smooth', 'clustered', 'retrieval_clean')
                     and _arg(c, '--N') in ('8', '16', '32', '64', '128') and _arg(c, '--seed') in ('0', '1', '2', '3')),
    'e2': lambda c: (_arg(c, '--d_v') in ('1', '2') and _arg(c, '--N') in ('8', '16', '24', '48')
                     and _arg(c, '--seed') == '0'),
}


def smoke(cmds: list[list[str]], exp: str = '') -> list[list[str]]:
    if exp in SMOKE_GRIDS:
        return [_set(c, '--steps', SMOKE_STEPS) for c in cmds if SMOKE_GRIDS[exp](c)]
    keep = []
    seen = set()
    for c in cmds:
        seed = _arg(c, '--seed')
        if seed not in (None, '0'):
            continue
        key = tuple(_arg(c, f) for f in ('--family', '--target', '--d_v', '--model', '--init_scale', '--lr'))
        if key in seen:
            continue
        seen.add(key)
        keep.append(_set(c, '--steps', SMOKE_STEPS))
    return keep[:4]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('exp', choices=sorted(BUILDERS))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cmds = [c for c in BUILDERS[args.exp]() if not os.path.exists(_out_of(c))]
    if args.smoke:
        cmds = smoke(cmds, args.exp)
    out = args.out or f'jobs/{args.exp}.jsonl'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        for c in cmds:
            f.write(json.dumps(_job(c, _out_of(c), args.exp)) + '\n')
    print(f'{args.exp}: {len(cmds)} jobs -> {out}')


if __name__ == '__main__':
    main()
