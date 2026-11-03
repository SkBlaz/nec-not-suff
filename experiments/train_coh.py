from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import torch

from spectrum import build_target, semiseparable_spectrum, split_coherence
from model import ValueLinearSSM, ReferenceTruncatedRank, estimate_op_norm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--T', type=int, default=512)
    p.add_argument('--d', type=int, default=8)
    p.add_argument('--d_v', type=int, default=4)
    p.add_argument('--K_mem', type=int, default=64)
    p.add_argument('--R', type=float, default=4.0)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--alpha', type=float, default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args()

    if os.path.exists(args.out):
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Q, K, A = build_target(args.family, T=args.T, d=args.d, K_mem=args.K_mem,
                           R=args.R, seed=args.seed, alpha=args.alpha)
    if Q is None:
        Q, K, _ = build_target('smooth', T=args.T, d=args.d, R=args.R,
                                seed=args.seed + 99999)
    pred = ReferenceTruncatedRank(A, args.N).predicted_error()
    coh = split_coherence(A, k=6, n_splits=12)
    s_top4 = semiseparable_spectrum(A, n_top=4).tolist()

    model = ValueLinearSSM(d_qk=args.d, d_v=args.d_v, N=args.N).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    A_t = torch.from_numpy(A).float().to(device)
    Q_t = torch.from_numpy(Q).float().to(device).expand(args.batch, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(args.batch, -1, -1)
    t0 = time.time()
    nan_count = 0
    last_loss = float('nan')
    for step in range(args.steps):
        V = torch.randn(args.batch, args.T, args.d_v, device=device)
        Y = torch.einsum('ts,bsv->btv', A_t, V)
        Yhat = model(Q_t, K_t, V)
        loss = (Yhat - Y).pow(2).mean()
        if not torch.isfinite(loss):
            nan_count += 1
            if nan_count > 5:
                json.dump(dict(family=args.family, N=args.N, seed=args.seed,
                               R=args.R, T=args.T, K_mem=args.K_mem,
                               alpha=args.alpha, predicted_lower_bound=pred,
                               achieved_error=float('nan'), ratio=float('nan'),
                               coherence_median=coh.get('median_principal_cos', float('nan')),
                               coherence_min=coh.get('min_principal_cos', float('nan')),
                               sigma1=s_top4[0], failure='nan'),
                          open(args.out, 'w'))
                return
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
    err = estimate_op_norm(model, Q, K, A, T=args.T, d_v=args.d_v, device=device, n_iter=30)
    rec = dict(family=args.family, N=args.N, seed=args.seed,
               R=args.R, T=args.T, K_mem=args.K_mem,
               alpha=args.alpha,
               predicted_lower_bound=float(pred),
               achieved_error=float(err),
               ratio=float(err / max(pred, 1e-12)),
               final_loss=last_loss,
               wall_time_sec=time.time() - t0,
               steps=args.steps, lr=args.lr, d=args.d, d_v=args.d_v, batch=args.batch,
               coherence_median=coh.get('median_principal_cos', float('nan')),
               coherence_min=coh.get('min_principal_cos', float('nan')),
               sigma1=s_top4[0],
               sigma2=s_top4[1],
               sigma3=s_top4[2],
               sigma4=s_top4[3],
               n_splits_used=coh.get('n_splits_used'),
               n_pairs=coh.get('n_pairs'))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rec, open(args.out, 'w'), indent=2)
    print(f"DONE {args.family} N={args.N} s{args.seed} R={args.R} K={args.K_mem}: pred={pred:.3e} err={err:.3e} ratio={rec['ratio']:.3f} coh={rec['coherence_median']:.3f}")


if __name__ == '__main__':
    main()
