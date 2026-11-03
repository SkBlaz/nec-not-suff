from __future__ import annotations
import argparse
import json
import math
import os
import time
import numpy as np
import torch

from spectrum import build_target
from model import (
    ValueLinearSSM,
    SharedStateSSM,
    ReferenceTruncatedRank,
    apply_sai_readout_init,
    estimate_op_norm,
)
from repro_utils import set_reproducible


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--T', type=int, default=512)
    p.add_argument('--d', type=int, default=8)
    p.add_argument('--d_v', type=int, default=4)
    p.add_argument('--K_mem', type=int, default=64)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--out', required=True)
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--model', choices=['value_linear', 'shared_state'], default='value_linear')
    p.add_argument('--alpha', type=float, default=None,
                   help="Mixing weight in [0,1] for family='alpha' (smooth<->retrieval).")
    p.add_argument('--init_scale', type=float, default=1.0,
                   help="Multiplier on initial parameter standard deviation.")
    p.add_argument('--init', choices=['random', 'sai_readout'], default='random',
                   help="Optional warm start. sai_readout analytically initializes ValueLinearSSM proj_c.")
    p.add_argument('--sai_ridge', type=float, default=1e-3)
    args = p.parse_args()

    if os.path.exists(args.out):
        print(f"[skip] {args.out} already exists")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    repro = set_reproducible(args.seed)

    Q, K, A = build_target(args.family, T=args.T, d=args.d, K_mem=args.K_mem,
                           seed=args.seed, alpha=args.alpha)
    if Q is None:
        Q, K, _ = build_target('smooth', T=args.T, d=args.d, seed=args.seed + 99999)
    pred = ReferenceTruncatedRank(A, args.N).predicted_error()

    if args.model == 'value_linear':
        model = ValueLinearSSM(d_qk=args.d, d_v=args.d_v, N=args.N).to(device)
    else:
        model = SharedStateSSM(d_qk=args.d, d_v=args.d_v, N=args.N).to(device)
    if args.init_scale != 1.0:
        with torch.no_grad():
            for p_ in model.parameters():
                if p_.dim() > 1:
                    p_.mul_(args.init_scale)
    init_info: dict[str, float | str] = {"init": args.init}
    if args.init == 'sai_readout':
        if args.model != 'value_linear':
            raise ValueError("--init sai_readout is only implemented for --model value_linear")
        init_info.update(apply_sai_readout_init(model, Q, K, A, ridge=args.sai_ridge, device=device))
    n_params = sum(p_.numel() for p_ in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    A_t = torch.from_numpy(A).float().to(device)
    Q_t = torch.from_numpy(Q).float().to(device).expand(args.batch, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(args.batch, -1, -1)

    t0 = time.time()
    losses: list[float] = []
    nan_count = 0
    for step in range(args.steps):
        V = torch.randn(args.batch, args.T, args.d_v, device=device)
        Y = torch.einsum('ts,bsv->btv', A_t, V)
        Yhat = model(Q_t, K_t, V)
        loss = (Yhat - Y).pow(2).mean()
        if not torch.isfinite(loss):
            nan_count += 1
            if nan_count > 5:
                rec = dict(family=args.family, N=args.N, seed=args.seed,
                           predicted_lower_bound=pred, achieved_error=float('nan'),
                           ratio=float('nan'), wall_time_sec=time.time() - t0,
                           reproducibility=repro,
                           steps=step, lr=args.lr, T=args.T, d=args.d, d_v=args.d_v,
                           K_mem=args.K_mem, batch=args.batch, n_params=n_params,
                           failure='persistent_nan', **init_info)
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                with open(args.out, 'w') as f:
                    json.dump(rec, f, indent=2)
                print(f"NAN -- bailing on {args.family} N={args.N} seed={args.seed}")
                return
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 10) == 0:
            losses.append(float(loss.item()))
            if not args.quiet:
                print(f"[{args.family} N={args.N} s{args.seed}] step {step:6d} loss {loss.item():.4e}")

    err = estimate_op_norm(model, Q, K, A, T=args.T, d_v=args.d_v, device=device, n_iter=200)

    rec = dict(family=args.family, N=args.N, seed=args.seed,
               predicted_lower_bound=float(pred),
               achieved_error=float(err),
               ratio=float(err / max(pred, 1e-12)),
               final_loss=float(loss.item()),
               loss_trajectory=losses,
               wall_time_sec=time.time() - t0,
               reproducibility=repro,
               steps=args.steps, lr=args.lr, T=args.T, d=args.d, d_v=args.d_v,
               K_mem=args.K_mem, batch=args.batch, n_params=n_params,
               model_type=args.model,
               alpha=args.alpha,
               init_scale=args.init_scale,
               **init_info)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(rec, f, indent=2)
    if not args.quiet:
        print(json.dumps({k: v for k, v in rec.items() if k != 'loss_trajectory'}, indent=2))
    else:
        print(f"DONE {args.family} N={args.N} s{args.seed}: pred={pred:.3e} err={err:.3e} ratio={rec['ratio']:.3f} t={rec['wall_time_sec']:.1f}s")


if __name__ == "__main__":
    main()
