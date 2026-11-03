from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import torch

from spectrum import build_target
from model import ValueLinearSSM, ReferenceTruncatedRank, estimate_op_norm


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    if os.path.exists(args.out):
        print(f'[skip] {args.out}')
        return

    fam = args.family
    N = args.N
    seed = args.seed
    T = 128 if fam == 'retrieval_clean' else 512
    d = 64 if fam == 'retrieval_clean' else 8
    K_mem = 64
    d_v = 4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    torch.manual_seed(seed)
    np.random.seed(seed)
    Q, K, A = build_target(fam, T=T, d=d, K_mem=K_mem, seed=seed)
    if Q is None:
        Q, K, _ = build_target('smooth', T=T, d=d, seed=seed + 99999)
    pred = ReferenceTruncatedRank(A, N).predicted_error()
    model = ValueLinearSSM(d_qk=d, d_v=d_v, N=N).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    A_t = torch.from_numpy(A).float().to(device)
    Q_t = torch.from_numpy(Q).float().to(device).expand(32, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(32, -1, -1)
    t0 = time.time()
    for step in range(args.steps):
        V = torch.randn(32, T, d_v, device=device)
        Y = torch.einsum('ts,bsv->btv', A_t, V)
        Yhat = model(Q_t, K_t, V)
        loss = (Yhat - Y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    err30 = estimate_op_norm(model, Q, K, A, T=T, d_v=d_v, device=device, n_iter=30)
    err200 = estimate_op_norm(model, Q, K, A, T=T, d_v=d_v, device=device, n_iter=200)
    rec = dict(
        family=fam, N=N, seed=seed,
        pred=float(pred), err30=float(err30), err200=float(err200),
        ratio30=float(err30 / max(pred, 1e-12)),
        ratio200=float(err200 / max(pred, 1e-12)),
        relative_under_30=float((err200 - err30) / max(err200, 1e-12)),
        wall=time.time() - t0,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(rec, f, indent=2)
    print(f"DONE {fam} N={N} s{seed}: err30={rec['err30']:.4e} err200={rec['err200']:.4e} "
          f"ratio30={rec['ratio30']:.3f} ratio200={rec['ratio200']:.3f} under={rec['relative_under_30']*100:.2f}% wall={rec['wall']:.1f}s")


if __name__ == '__main__':
    main()
