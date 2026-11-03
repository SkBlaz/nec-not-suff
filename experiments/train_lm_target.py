from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from model import ValueLinearSSM, ReferenceTruncatedRank, apply_sai_readout_init, estimate_op_norm
from repro_utils import set_reproducible


def get_attention_from_cache(model_name: str, prompt_idx: int, layer: int,
                              head: int, T: int, d_proj: int = 8,
                              proj_seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    cache = f"results/lm_cache/{model_name.replace('/', '_')}.npz"
    if not os.path.exists(cache):
        return None
    npz = np.load(cache)
    key = f'A_p{prompt_idx}_L{layer}'
    if key not in npz.files:
        return None
    A_all = npz[key]
    h = npz[f'h_p{prompt_idx}']
    A = A_all[head]
    rng = np.random.default_rng(proj_seed)
    d_model = h.shape[1]
    R = rng.standard_normal((d_model, d_proj)).astype(np.float32) / np.sqrt(d_model)
    QK = h @ R
    QK = QK / (np.linalg.norm(QK, axis=1, keepdims=True) + 1e-9) * 4.0
    return QK.copy(), QK.copy(), A


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', required=True)
    p.add_argument('--prompt_idx', type=int, required=True)
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--head', type=int, required=True)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--T', type=int, default=256)
    p.add_argument('--d_v', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--out', required=True)
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--d_proj', type=int, default=8,
                   help='Dimension of the random Gaussian projection of LM hidden states used as (Q,K)')
    p.add_argument('--proj_seed', type=int, default=0,
                   help='Seed for the (Q,K) projection (independent of training seed)')
    p.add_argument('--init', choices=['random', 'sai_readout'], default='random',
                   help='Optional warm start. sai_readout analytically initializes ValueLinearSSM proj_c.')
    p.add_argument('--sai_ridge', type=float, default=1e-3)
    args = p.parse_args()
    if os.path.exists(args.out):
        return

    sys.stdout.reconfigure(line_buffering=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    repro = set_reproducible(args.seed)

    cached = get_attention_from_cache(args.model_name, args.prompt_idx,
                                       args.layer, args.head, args.T,
                                       d_proj=args.d_proj, proj_seed=args.proj_seed)
    if cached is None:
        sys.exit(f'No cache hit for {args.model_name} p{args.prompt_idx} L{args.layer}')
    Q, K, A = cached
    eff_T = A.shape[0]

    pred = ReferenceTruncatedRank(A, args.N).predicted_error()
    print(f'  eff_T={eff_T}  pred={pred:.4e}')

    model = ValueLinearSSM(d_qk=Q.shape[1], d_v=args.d_v, N=args.N).to(device)
    init_info: dict[str, float | str] = {"init": args.init}
    if args.init == 'sai_readout':
        init_info.update(apply_sai_readout_init(model, Q, K, A, ridge=args.sai_ridge, device=device))
    n_params = sum(p_.numel() for p_ in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    A_t = torch.from_numpy(A).float().to(device)
    Q_t = torch.from_numpy(Q).float().to(device).expand(args.batch, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(args.batch, -1, -1)

    t0 = time.time()
    losses: list[float] = []
    final_loss = float('nan')
    status = 'completed'
    for step in range(args.steps):
        V = torch.randn(args.batch, eff_T, args.d_v, device=device)
        Y = torch.einsum('ts,bsv->btv', A_t, V)
        Yhat = model(Q_t, K_t, V)
        loss = (Yhat - Y).pow(2).mean()
        if not torch.isfinite(loss):
            print('[NaN] step', step)
            status = 'failed_nonfinite_loss'
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 5) == 0:
            losses.append(float(loss.item()))
            if not args.quiet:
                print(f'  step {step:6d}  loss {loss.item():.4e}')
        final_loss = float(loss.item())

    if status == 'completed' and np.isfinite(final_loss):
        err = estimate_op_norm(model, Q, K, A, T=eff_T, d_v=args.d_v, device=device, n_iter=80)
    else:
        err = float('nan')

    rec = dict(
        model_name=args.model_name, prompt_idx=args.prompt_idx,
        layer=args.layer, head=args.head, N=args.N,
        T=eff_T, d_qk=int(Q.shape[1]), d_v=args.d_v, seed=args.seed,
        d_proj=args.d_proj, proj_seed=args.proj_seed,
        predicted_lower_bound=float(pred),
        achieved_error=float(err),
        ratio=float(err / max(pred, 1e-12)),
        final_loss=float(final_loss),
        status=status,
        reproducibility=repro,
        loss_trajectory=losses,
        wall_time_sec=time.time() - t0,
        steps=args.steps, lr=args.lr, batch=args.batch, n_params=n_params,
        **init_info,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(rec, f, indent=2)
    print(f'DONE {args.model_name} L{args.layer} H{args.head} p{args.prompt_idx} N{args.N}: '
          f'pred={pred:.3e} err={err:.3e} ratio={rec["ratio"]:.3f} t={rec["wall_time_sec"]:.1f}s')


if __name__ == '__main__':
    main()
