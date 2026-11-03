from __future__ import annotations
import json
import os

FAMILIES = ['smooth', 'retrieval', 'clustered', 'interp']
RS = [2.0, 4.0, 8.0]
K_MEMS = [32, 64, 128]
SEEDS = [0, 1, 2, 3, 4]
NS = [16, 32]

with open('e15_jobs.jsonl', 'w') as out:
    n = 0
    for fam in FAMILIES:
        for R in RS:
            for K in K_MEMS:
                for s in SEEDS:
                    for N in NS:
                        out_path = f'results/e15_coh/{fam}_R{R}_K{K}_N{N}_s{s}.json'
                        log_path = f'logs/e15_{fam}_R{R}_K{K}_N{N}_s{s}.log'
                        if os.path.exists(out_path):
                            continue
                        cmd = [
                            'python', '-u', 'train_coh.py',
                            '--family', fam, '--R', str(R), '--K_mem', str(K),
                            '--N', str(N), '--seed', str(s),
                            '--T', '512', '--d', '8', '--d_v', '4',
                            '--steps', '3000', '--batch', '32', '--lr', '3e-3',
                            '--out', out_path, '--quiet',
                        ]
                        out.write(json.dumps({'cmd': cmd, 'log': log_path, 'out': out_path}) + '\n')
                        n += 1
    ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
    for a in ALPHAS:
        for s in [0, 1, 2]:
            for N in NS:
                out_path = f'results/e15_coh/alpha_{a}_N{N}_s{s}.json'
                log_path = f'logs/e15_alpha_{a}_N{N}_s{s}.log'
                if os.path.exists(out_path):
                    continue
                cmd = [
                    'python', '-u', 'train_coh.py',
                    '--family', 'alpha', '--R', '4.0', '--K_mem', '64',
                    '--alpha', str(a), '--N', str(N), '--seed', str(s),
                    '--T', '512', '--d', '8', '--d_v', '4',
                    '--steps', '3000', '--batch', '32', '--lr', '3e-3',
                    '--out', out_path, '--quiet',
                ]
                out.write(json.dumps({'cmd': cmd, 'log': log_path, 'out': out_path}) + '\n')
                n += 1
print(f'wrote {n} jobs to e15_jobs.jsonl')
