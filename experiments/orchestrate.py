from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', nargs='+', type=int, required=True)
    p.add_argument('--jobs', required=True, help='path to jobs.jsonl')
    p.add_argument('--max-concurrent-per-gpu', type=int, default=1)
    args = p.parse_args()

    with open(args.jobs) as f:
        jobs = [json.loads(line) for line in f if line.strip()]
    print(f"loaded {len(jobs)} jobs across {len(args.gpus)} GPUs")
    pending = list(jobs)
    running: dict[int, list[subprocess.Popen]] = {g: [] for g in args.gpus}
    t0 = time.time()
    n_done = 0
    n_failed = 0

    while pending or any(running[g] for g in args.gpus):
        for g in args.gpus:
            running[g] = [p for p in running[g] if (p.poll() is None) or _finalize(p)]
            running[g] = [p for p in running[g] if p.poll() is None]
        for g in args.gpus:
            while pending and len(running[g]) < args.max_concurrent_per_gpu:
                job = pending.pop(0)
                if os.path.exists(job.get('out', '')):
                    n_done += 1
                    continue
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = str(g)
                log_f = open(job['log'], 'w')
                p_proc = subprocess.Popen(job['cmd'], env=env, stdout=log_f,
                                           stderr=subprocess.STDOUT)
                p_proc.log_f = log_f
                p_proc.job = job
                running[g].append(p_proc)
        time.sleep(2)
        n_done_new = sum(1 for j in jobs if os.path.exists(j.get('out', '')))
        if n_done_new != n_done:
            elapsed = time.time() - t0
            n_done = n_done_new
            n_total = len(jobs)
            n_running = sum(len(running[g]) for g in args.gpus)
            n_pending = len(pending)
            rate = n_done / max(elapsed, 1)
            eta = (n_total - n_done) / max(rate, 1e-9)
            print(f"  [{elapsed:6.0f}s] done {n_done}/{n_total}  running {n_running}  pending {n_pending}  rate {rate:.2f}/s  eta {eta:.0f}s",
                  flush=True)
    elapsed = time.time() - t0
    print(f"all done in {elapsed:.1f}s")


def _finalize(p: subprocess.Popen) -> bool:
    try:
        p.log_f.close()
    except Exception:
        pass
    return False


if __name__ == '__main__':
    main()
