from __future__ import annotations
import json
import os
import sys

import numpy as np
import torch

from spectrum import build_target
from model import ValueLinearSSM, ReferenceTruncatedRank, estimate_op_norm
from mamba_minimal import (
    ValueSelectiveSSM, SharedValueSelectiveSSM, estimate_op_norm_mamba,
)


def reference_scan_value_selective(Q, K, V, model: ValueSelectiveSSM):
    Bsz, T, _ = V.shape
    qkv = torch.cat([Q, K, V], dim=-1)
    lam = torch.nn.functional.softplus(model.proj_lam(qkv)).view(Bsz, T, model.N, model.d_v)
    b = model.proj_b(qkv).view(Bsz, T, model.N, model.d_v)
    c = model.proj_c(qkv).view(Bsz, T, model.N, model.d_v)
    dt = torch.nn.functional.softplus(model.proj_dt(qkv)).unsqueeze(2)
    log_a = torch.clamp(-dt * lam, min=-8.0)
    a = torch.exp(log_a)
    h = torch.zeros(Bsz, model.N, model.d_v, device=V.device, dtype=V.dtype)
    ys = []
    for t in range(T):
        h = a[:, t] * h + b[:, t] * V[:, t].unsqueeze(1)
        y = (c[:, t] * h).sum(dim=1)
        ys.append(y)
    return torch.stack(ys, dim=1)


def t1_chunked_vs_reference(seed: int = 0) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    Bsz, T, d_qk, d_v, N = 4, 64, 8, 4, 8
    model = ValueSelectiveSSM(d_qk=d_qk, d_v=d_v, N=N).to(device)
    Q = torch.randn(Bsz, T, d_qk, device=device)
    K = torch.randn(Bsz, T, d_qk, device=device)
    V = torch.randn(Bsz, T, d_v, device=device)
    with torch.no_grad():
        y_chunk = model(Q, K, V, chunk=8)
        y_ref = reference_scan_value_selective(Q, K, V, model)
    diff = (y_chunk - y_ref).abs()
    return dict(
        test='t1_chunked_vs_reference',
        max_abs_diff=float(diff.max().item()),
        mean_abs_diff=float(diff.mean().item()),
        rel_diff=float((diff / (y_ref.abs() + 1e-9)).max().item()),
        passed=bool(diff.max().item() < 1e-3),
    )


def t2_value_linear_subclass(seed: int = 0) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, d, K_mem, d_v, N = 256, 8, 32, 4, 4
    Q, K, A = build_target('retrieval', T=T, d=d, K_mem=K_mem, seed=seed)
    pred = ReferenceTruncatedRank(A, N).predicted_error()

    Q_t = torch.from_numpy(Q).float().to(device).expand(8, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(8, -1, -1)
    A_t = torch.from_numpy(A).float().to(device)

    def train(model_cls, n_steps=2000):
        n_steps = int(os.environ.get('MAMBA_SANITY_STEPS', n_steps))
        m = model_cls(d_qk=d, d_v=d_v, N=N).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for step in range(n_steps):
            V = torch.randn(8, T, d_v, device=device)
            Y = torch.einsum('ts,bsv->btv', A_t, V)
            Yhat = m(Q_t, K_t, V)
            loss = (Yhat - Y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return m

    m_lin = train(ValueLinearSSM)
    m_sel = train(ValueSelectiveSSM)
    err_lin = estimate_op_norm(m_lin, Q, K, A, T=T, d_v=d_v, device=device, n_iter=40)
    err_sel = estimate_op_norm_mamba(m_sel, Q, K, A, T=T, d_v=d_v, device=device, n_iter=40)
    return dict(
        test='t2_value_linear_subclass',
        pred=float(pred),
        err_value_linear=float(err_lin),
        err_value_selective=float(err_sel),
        ratio_lin=float(err_lin / max(pred, 1e-12)),
        ratio_sel=float(err_sel / max(pred, 1e-12)),
        relative_diff=float(abs(err_lin - err_sel) / max(err_lin, 1e-12)),
        passed=bool(err_sel >= 0.5 * err_lin and err_sel <= 2.0 * err_lin),
    )


def t3_one_state_below_baseline(seed: int = 0) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, d, d_v, N = 256, 8, 4, 1
    Q, K, A = build_target('smooth', T=T, d=d, seed=seed)
    pred = ReferenceTruncatedRank(A, N).predicted_error()
    Q_t = torch.from_numpy(Q).float().to(device).expand(8, -1, -1)
    K_t = torch.from_numpy(K).float().to(device).expand(8, -1, -1)
    A_t = torch.from_numpy(A).float().to(device)

    def train(model_cls, n_steps=1500):
        n_steps = int(os.environ.get('MAMBA_SANITY_STEPS', n_steps))
        m = model_cls(d_qk=d, d_v=d_v, N=N).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for step in range(n_steps):
            V = torch.randn(8, T, d_v, device=device)
            Y = torch.einsum('ts,bsv->btv', A_t, V)
            Yhat = m(Q_t, K_t, V)
            loss = (Yhat - Y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return m

    m_lin = train(ValueLinearSSM)
    m_sel = train(ValueSelectiveSSM)
    err_lin = estimate_op_norm(m_lin, Q, K, A, T=T, d_v=d_v, device=device, n_iter=40)
    err_sel = estimate_op_norm_mamba(m_sel, Q, K, A, T=T, d_v=d_v, device=device, n_iter=40)
    return dict(
        test='t3_smooth_N1',
        pred=float(pred),
        err_value_linear=float(err_lin),
        err_value_selective=float(err_sel),
        ratio_lin=float(err_lin / max(pred, 1e-12)),
        ratio_sel=float(err_sel / max(pred, 1e-12)),
        passed=bool(err_sel >= 0.5 * err_lin),
    )


def main():
    sys.stdout.reconfigure(line_buffering=True)
    out = 'results/mamba_sanity.json'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = []
    for fn in [t1_chunked_vs_reference, t2_value_linear_subclass,
               t3_one_state_below_baseline]:
        print(f'Running {fn.__name__}...')
        r = fn(seed=0)
        results.append(r)
        print(f'  -> {r}')
    json.dump(results, open(out, 'w'), indent=2)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
