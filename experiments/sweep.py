from __future__ import annotations
import argparse
import os
import subprocess
import time
from collections import deque


E1_FAMILIES = ['smooth', 'clustered', 'retrieval', 'retrieval_clean', 'interp']
E1_NS = [8, 16, 32, 64, 128, 256, 512]
E1_SEEDS = [0, 1, 2]


def e1_jobs() -> list[list[str]]:
    jobs = []
    for fam in E1_FAMILIES:
        for N in E1_NS:
            for seed in E1_SEEDS:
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


def e2_jobs() -> list[list[str]]:
    jobs = []
    for d_v in [1, 2, 4, 8]:
        for N in [8, 16, 24, 48, 96, 192, 384]:
            for seed in [0, 1, 2, 3]:
                out = f'results/e2/dv{d_v}_N{N}_s{seed}.json'
                if os.path.exists(out):
                    continue
                cmd = [
                    'python', 'train.py',
                    '--family', 'retrieval_clean',
                    '--N', str(N),
                    '--seed', str(seed),
                    '--out', out,
                    '--quiet',
                    '--T', '48',
                    '--d', '24',
                    '--d_v', str(d_v),
                    '--K_mem', '24',
                    '--steps', '5000',
                ]
                jobs.append(cmd)
    return jobs


def run(jobs: list[list[str]], gpus: list[int], log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    queue = deque(jobs)
    in_flight: dict[int, tuple[subprocess.Popen, list[str], float]] = {}
    total = len(queue)
    done = 0
    failures: list[tuple[list[str], int]] = []
    print(f"[sweep] launching {total} runs across {len(gpus)} GPUs: {gpus}")
    t_start = time.time()

    while queue or in_flight:
        for g in gpus:
            if g in in_flight:
                continue
            if not queue:
                continue
            cmd = queue.popleft()
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(g)
            log_name = f"{log_dir}/g{g}_{int(time.time()*1000) % 100000000}.log"
            log_f = open(log_name, 'a')
            log_f.write(f"=== {' '.join(cmd)} ===\n")
            log_f.flush()
            p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            in_flight[g] = (p, cmd, time.time())
            print(f"  [GPU {g}] launched: {' '.join(cmd[3:])}")
        time.sleep(2.0)
        finished = []
        for g, (p, cmd, t0) in list(in_flight.items()):
            rc = p.poll()
            if rc is None:
                continue
            finished.append(g)
            done += 1
            wall = time.time() - t0
            tag = ' '.join(cmd[3:])
            if rc == 0:
                print(f"  [GPU {g}] OK ({wall:.0f}s)  {tag}    [{done}/{total}]")
            else:
                print(f"  [GPU {g}] FAIL rc={rc} ({wall:.0f}s)  {tag}")
                failures.append((cmd, rc))
        for g in finished:
            del in_flight[g]
    print(f"[sweep] all done in {(time.time()-t_start)/60:.1f}min  ({done}/{total} runs, {len(failures)} failures)")
    if failures:
        print("Failures:")
        for cmd, rc in failures:
            print(f"  rc={rc} {' '.join(cmd)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--exp', choices=['e1', 'e2'], default='e1')
    p.add_argument('--gpus', default='0,1,2,3')
    args = p.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]
    if args.exp == 'e1':
        jobs = e1_jobs()
    else:
        jobs = e2_jobs()
    run(jobs, gpus, log_dir=f'logs/{args.exp}')


if __name__ == "__main__":
    main()
