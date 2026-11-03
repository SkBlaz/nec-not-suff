from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueSelectiveSSM(nn.Module):
    def __init__(self, d_qk: int, d_v: int, N: int, hidden: int = 32, chunk: int = 32):
        super().__init__()
        self.N = N
        self.d_v = d_v
        self.chunk = chunk
        d_in = 2 * d_qk + d_v
        self.proj_lam = nn.Linear(d_in, N * d_v)
        self.proj_b = nn.Linear(d_in, N * d_v)
        self.proj_c = nn.Linear(d_in, N * d_v)
        self.proj_dt = nn.Linear(d_in, d_v)
        nn.init.zeros_(self.proj_lam.bias)
        nn.init.zeros_(self.proj_b.bias)
        nn.init.zeros_(self.proj_c.bias)
        nn.init.constant_(self.proj_dt.bias, -2.0)

    def forward(self, Q, K, V, chunk: int | None = None):
        chunk = chunk or self.chunk
        Bsz, T, _ = V.shape
        qkv = torch.cat([Q, K, V], dim=-1)
        lam = F.softplus(self.proj_lam(qkv)).view(Bsz, T, self.N, self.d_v)
        b = self.proj_b(qkv).view(Bsz, T, self.N, self.d_v)
        c = self.proj_c(qkv).view(Bsz, T, self.N, self.d_v)
        dt = F.softplus(self.proj_dt(qkv)).unsqueeze(2)
        log_a = torch.clamp(-dt * lam, min=-8.0)
        h_carry = torch.zeros(Bsz, self.N, self.d_v, device=V.device, dtype=V.dtype)
        ys: list[torch.Tensor] = []
        for cs in range(0, T, chunk):
            ce = min(cs + chunk, T)
            la = log_a[:, cs:ce, :, :]
            bs = b[:, cs:ce, :, :]
            cs_ = c[:, cs:ce, :, :]
            Vs = V[:, cs:ce, :].unsqueeze(2)
            log_G = torch.cumsum(la, dim=1)
            bv = bs * Vs
            G_inv = torch.exp(-log_G)
            G = torch.exp(log_G)
            scan = torch.cumsum(G_inv * bv, dim=1)
            h = G * scan + G * h_carry.unsqueeze(1)
            y = (cs_ * h).sum(dim=2)
            ys.append(y)
            h_carry = h[:, -1, :, :]
        return torch.cat(ys, dim=1)


class SharedValueSelectiveSSM(nn.Module):
    def __init__(self, d_qk: int, d_v: int, N: int, chunk: int = 32):
        super().__init__()
        self.N = N
        self.d_v = d_v
        self.chunk = chunk
        d_in = 2 * d_qk + d_v
        self.proj_lam = nn.Linear(d_in, N)
        self.proj_P = nn.Linear(d_in, N * d_v)
        self.proj_O = nn.Linear(d_in, d_v * N)
        self.proj_dt = nn.Linear(d_in, 1)
        nn.init.zeros_(self.proj_lam.bias)
        nn.init.zeros_(self.proj_P.bias)
        nn.init.zeros_(self.proj_O.bias)
        nn.init.constant_(self.proj_dt.bias, -2.0)

    def forward(self, Q, K, V, chunk: int | None = None):
        chunk = chunk or self.chunk
        Bsz, T, _ = V.shape
        qkv = torch.cat([Q, K, V], dim=-1)
        lam = F.softplus(self.proj_lam(qkv))
        P = self.proj_P(qkv).view(Bsz, T, self.N, self.d_v)
        O = self.proj_O(qkv).view(Bsz, T, self.d_v, self.N)
        dt = F.softplus(self.proj_dt(qkv))
        log_a = torch.clamp(-dt * lam, min=-8.0)
        bv = torch.einsum('btnc,btc->btn', P, V)
        h_carry = torch.zeros(Bsz, self.N, device=V.device, dtype=V.dtype)
        ys: list[torch.Tensor] = []
        for cs in range(0, T, chunk):
            ce = min(cs + chunk, T)
            la = log_a[:, cs:ce, :]
            log_G = torch.cumsum(la, dim=1)
            bv_chunk = bv[:, cs:ce, :]
            G_inv = torch.exp(-log_G)
            G = torch.exp(log_G)
            scan = torch.cumsum(G_inv * bv_chunk, dim=1)
            h = G * scan + G * h_carry.unsqueeze(1)
            O_chunk = O[:, cs:ce, :, :]
            y = torch.einsum('btcn,btn->btc', O_chunk, h)
            ys.append(y)
            h_carry = h[:, -1, :]
        return torch.cat(ys, dim=1)


def estimate_op_norm_mamba(model, Q, K, A, T, d_v, device, n_iter: int = 30,
                            tol: float = 1e-3) -> float:
    import numpy as np
    model.eval()
    saved_grad = []
    for p in model.parameters():
        saved_grad.append(p.requires_grad)
        p.requires_grad_(False)
    A_t = torch.from_numpy(A).float().to(device)
    Q_t = torch.from_numpy(Q).float().to(device)[None]
    K_t = torch.from_numpy(K).float().to(device)[None]
    V = torch.randn(1, T, d_v, device=device)
    V = V / (V.flatten().norm() + 1e-30)
    last = 0.0
    for it in range(n_iter):
        V_var = V.detach().requires_grad_(True)
        AV = torch.einsum('ts,bsv->btv', A_t, V_var)
        MV = model(Q_t, K_t, V_var)
        R = AV - MV
        sigma = R.flatten().norm()
        grad_V = torch.autograd.grad(sigma, V_var)[0]
        new_V = grad_V / (grad_V.flatten().norm() + 1e-30)
        cur = float(sigma.item())
        if it > 5 and abs(cur - last) / (last + 1e-30) < tol:
            last = cur
            break
        last = cur
        V = new_V.detach()
    for p, was_grad in zip(model.parameters(), saved_grad):
        p.requires_grad_(was_grad)
    return last
