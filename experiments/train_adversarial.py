from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import torch

from adversarial_targets import (
    make_multiplicative_copy, make_v_keyed_retrieve, make_v_gate,
    linearize_target,
)
from model import ValueLinearSSM, ReferenceTruncatedRank, estimate_op_norm
from mamba_minimal import (
    ValueSelectiveSSM, SharedValueSelectiveSSM, estimate_op_norm_mamba,
)
from repro_utils import set_reproducible


TARGETS = {
    'multiplicative_copy': lambda T, d_v, seed: (
        make_multiplicative_copy(T, d_v, K_lag=8, seed=seed)),
    'v_keyed_retrieve': lambda T, d_v, seed: (
        make_v_keyed_retrieve(T, d_v, n_keys=8, seed=seed)),
    'v_gate': lambda T, d_v, seed: (
        make_v_gate(T, d_v, K_lag=8, seed=seed)),
}


def estimate_residual(model, f, T, d_v, device, n_iter=30, batch=8):
    model.eval()
    saved = []
    for p in model.parameters():
        saved.append(p.requires_grad)
        p.requires_grad_(False)
    V = torch.randn(batch, T, d_v, device=device)
    V = V / (V.flatten().norm() + 1e-30)
    last = 0.0
    for it in range(n_iter):
        V_var = V.detach().requires_grad_(True)
        Y = f(V_var)
        Q = torch.zeros(batch, T, 1, device=device)
        K = torch.zeros(batch, T, 1, device=device)
        d_qk = int(getattr(model, 'd_qk', 4))
        MV = model(Q.expand(-1, -1, d_qk), K.expand(-1, -1, d_qk), V_var)
        R = Y - MV
        sigma = R.flatten().norm()
        grad_V = torch.autograd.grad(sigma, V_var)[0]
        new_V = grad_V / (grad_V.flatten().norm() + 1e-30)
        cur = float(sigma.item())
        if it > 5 and abs(cur - last) / (abs(last) + 1e-30) < 1e-3:
            last = cur
            break
        last = cur
        V = new_V.detach()
    for p, was_grad in zip(model.parameters(), saved):
        p.requires_grad_(was_grad)
    return last


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--target', required=True, choices=list(TARGETS.keys()))
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--T', type=int, default=256)
    p.add_argument('--d_v', type=int, default=4)
    p.add_argument('--d_qk', type=int, default=4)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--model', choices=['value_linear', 'mamba1', 'mamba2'], required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args()

    if os.path.exists(args.out):
        print(f"[skip] {args.out}")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    repro = set_reproducible(args.seed)

    f = TARGETS[args.target](args.T, args.d_v, args.seed)
    if hasattr(f, 'linearization'):
        A = f.linearization()
    else:
        A = linearize_target(f, args.T, args.d_v, n_probe=256, device='cpu', seed=args.seed)
    pred = ReferenceTruncatedRank(A, args.N).predicted_error()
    with torch.no_grad():
        Vb = torch.randn(64, args.T, args.d_v)
        Yb = f(Vb)
        no_info = float(Yb.flatten().norm().item() / max(Vb.flatten().norm().item(), 1e-12))

    if args.model == 'value_linear':
        model = ValueLinearSSM(d_qk=args.d_qk, d_v=args.d_v, N=args.N).to(device)
    elif args.model == 'mamba1':
        model = ValueSelectiveSSM(d_qk=args.d_qk, d_v=args.d_v, N=args.N).to(device)
    else:
        model = SharedValueSelectiveSSM(d_qk=args.d_qk, d_v=args.d_v, N=args.N).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    t0 = time.time()
    losses = []
    nan_count = 0
    best_loss = float('inf')
    best_state = None
    for step in range(args.steps):
        Q = torch.randn(args.batch, args.T, args.d_qk, device=device) * 0.5
        Kt = torch.randn(args.batch, args.T, args.d_qk, device=device) * 0.5
        V = torch.randn(args.batch, args.T, args.d_v, device=device)
        with torch.no_grad():
            Y = f(V)
        Yhat = model(Q, Kt, V)
        loss = (Yhat - Y).pow(2).mean()
        if not torch.isfinite(loss):
            nan_count += 1
            if best_state is not None:
                model.load_state_dict(best_state)
            if nan_count > 50:
                if best_state is not None:
                    model.load_state_dict(best_state)
                rec = dict(target=args.target, model=args.model, N=args.N, seed=args.seed,
                           predicted_lower_bound=pred, achieved_error=float('nan'),
                           ratio=float('nan'), failure='nan_after_revert',
                           best_loss=best_loss,
                           wall_time_sec=time.time() - t0,
                           reproducibility=repro)
                break
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        if torch.isfinite(loss) and loss.item() < best_loss:
            params_ok = all(torch.isfinite(v).all().item()
                            for v in model.state_dict().values()
                            if v.dtype.is_floating_point)
            if params_ok:
                best_loss = float(loss.item())
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step % max(1, args.steps // 10) == 0:
            losses.append(float(loss.item()))
            if not args.quiet:
                print(f"[{args.target} {args.model} N={args.N} s{args.seed}] step {step:6d} loss {loss.item():.4e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    err = estimate_residual(model, f, args.T, args.d_v, device)
    model.eval()
    with torch.no_grad():
        test_mse_chunks = []
        for _ in range(8):
            V_test = torch.randn(args.batch, args.T, args.d_v, device=device)
            Y_test = f(V_test)
            Q_test = torch.randn(args.batch, args.T, args.d_qk, device=device) * 0.5
            Kt_test = torch.randn(args.batch, args.T, args.d_qk, device=device) * 0.5
            Yhat_test = model(Q_test, Kt_test, V_test)
            mse_step = float(((Yhat_test - Y_test) ** 2).mean().item())
            if np.isfinite(mse_step):
                test_mse_chunks.append(mse_step)
        test_mse = sum(test_mse_chunks) / max(len(test_mse_chunks), 1) if test_mse_chunks else float('nan')
        baseline_mse_chunks = []
        for _ in range(8):
            V_b = torch.randn(args.batch, args.T, args.d_v, device=device)
            Y_b = f(V_b)
            baseline_mse_chunks.append(float((Y_b ** 2).mean().item()))
        baseline_mse = sum(baseline_mse_chunks) / len(baseline_mse_chunks)

    rec = dict(target=args.target, model=args.model, N=args.N, seed=args.seed,
               predicted_lower_bound=float(pred),
               no_info_baseline=float(no_info),
               baseline_mse=float(baseline_mse),
               test_mse=float(test_mse),
               relative_mse=float(test_mse / max(baseline_mse, 1e-12)),
               achieved_error=float(err),
               ratio=float(err / max(pred, 1e-12)),
               relative_to_baseline=float(err / max(no_info, 1e-12)),
               final_loss=float(loss.item()),
               loss_trajectory=losses,
               wall_time_sec=time.time() - t0,
               reproducibility=repro,
               steps=args.steps, lr=args.lr, T=args.T, d_v=args.d_v,
               batch=args.batch, n_params=n_params)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rec, open(args.out, 'w'), indent=2)
    print(f"DONE {args.target} {args.model} N={args.N} s{args.seed}: pred={pred:.3e} err={err:.3e} ratio={rec['ratio']:.3f} t={rec['wall_time_sec']:.1f}s")


if __name__ == '__main__':
    main()
