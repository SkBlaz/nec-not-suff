from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReferenceTruncatedRank:
    def __init__(self, A: np.ndarray, N: int):
        self.A = A
        self.N = N

    def predicted_error(self) -> float:
        from spectrum import semiseparable_spectrum
        s = semiseparable_spectrum(self.A, n_top=self.N + 2)
        return float(s[self.N])


class ValueLinearSSM(nn.Module):
    def __init__(self, d_qk: int, d_v: int, N: int):
        super().__init__()
        self.N = N
        self.d_v = d_v
        self.proj_lam = nn.Linear(2 * d_qk, N)
        self.proj_b = nn.Linear(2 * d_qk, N)
        self.proj_c = nn.Linear(2 * d_qk, N)
        self.proj_dt = nn.Linear(2 * d_qk, 1)
        nn.init.zeros_(self.proj_lam.bias)
        nn.init.zeros_(self.proj_b.bias)
        nn.init.zeros_(self.proj_c.bias)
        nn.init.constant_(self.proj_dt.bias, -2.0)

    def forward(self, Q, K, V, chunk: int = 8):
        Bsz, T, _ = V.shape
        qk = torch.cat([Q, K], dim=-1)
        lam = F.softplus(self.proj_lam(qk))
        b = self.proj_b(qk)
        c = self.proj_c(qk)
        dt = F.softplus(self.proj_dt(qk))
        log_a = torch.clamp(-dt * lam, min=-8.0)
        h_carry = torch.zeros(Bsz, self.N, self.d_v, device=V.device, dtype=V.dtype)
        ys: list[torch.Tensor] = []
        for cs in range(0, T, chunk):
            ce = min(cs + chunk, T)
            la = log_a[:, cs:ce, :]
            bs = b[:, cs:ce, :]
            cs_ = c[:, cs:ce, :]
            Vs = V[:, cs:ce, :]
            log_G = torch.cumsum(la, dim=1)
            bv = bs.unsqueeze(-1) * Vs.unsqueeze(2)
            deflated = torch.exp(-log_G).unsqueeze(-1) * bv
            scan = torch.cumsum(deflated, dim=1)
            G = torch.exp(log_G).unsqueeze(-1)
            h = G * scan + G * h_carry.unsqueeze(1)
            y = (cs_.unsqueeze(-1) * h).sum(dim=2)
            ys.append(y)
            h_carry = h[:, -1, :, :]
        return torch.cat(ys, dim=1)


@torch.no_grad()
def apply_sai_readout_init(
    model: ValueLinearSSM,
    Q: np.ndarray,
    K: np.ndarray,
    A: np.ndarray,
    ridge: float = 1e-3,
    device: str = "cuda",
) -> dict[str, float]:
    if not isinstance(model, ValueLinearSSM):
        raise TypeError("SAI readout initialization is implemented for ValueLinearSSM only")

    dtype = torch.float64
    Q_t = torch.as_tensor(Q, dtype=dtype, device=device)
    K_t = torch.as_tensor(K, dtype=dtype, device=device)
    A_t = torch.as_tensor(A, dtype=dtype, device=device)
    qk = torch.cat([Q_t, K_t], dim=-1)
    T = int(qk.shape[0])
    N = int(model.N)

    qk_model = qk.to(dtype=next(model.parameters()).dtype)
    lam = F.softplus(model.proj_lam(qk_model)).to(dtype)
    b = model.proj_b(qk_model).to(dtype)
    dt = F.softplus(model.proj_dt(qk_model)).to(dtype)
    log_a = torch.clamp(-dt * lam, min=-8.0)
    prefix = torch.cumsum(log_a, dim=0)

    eye_N = torch.eye(N, dtype=dtype, device=device)
    c_targets = torch.zeros(T, N, dtype=dtype, device=device)
    row_sse = 0.0
    row_count = 0
    lam_ridge = float(ridge)

    for t in range(T):
        coeff = b[: t + 1] * torch.exp(prefix[t].unsqueeze(0) - prefix[: t + 1])
        target = A_t[t, : t + 1]
        gram = coeff.T @ coeff + lam_ridge * eye_N
        rhs = coeff.T @ target
        c_t = torch.linalg.solve(gram, rhs)
        c_targets[t] = c_t
        resid = coeff @ c_t - target
        row_sse += float((resid * resid).sum().item())
        row_count += int(target.numel())

    qk_aug = torch.cat([qk, torch.ones(T, 1, dtype=dtype, device=device)], dim=-1)
    d_aug = int(qk_aug.shape[1])
    eye_D = torch.eye(d_aug, dtype=dtype, device=device)
    theta_t = torch.linalg.solve(qk_aug.T @ qk_aug + lam_ridge * eye_D, qk_aug.T @ c_targets)
    theta = theta_t.T.to(dtype=next(model.parameters()).dtype)
    model.proj_c.weight.copy_(theta[:, :-1])
    model.proj_c.bias.copy_(theta[:, -1])

    pred_c = qk_aug @ theta_t
    readout_rmse = float(torch.sqrt(torch.mean((pred_c - c_targets) ** 2)).item())
    row_rmse = float(np.sqrt(row_sse / max(row_count, 1)))
    return {
        "sai_row_rmse": row_rmse,
        "sai_readout_rmse": readout_rmse,
        "sai_ridge": lam_ridge,
    }


class SharedStateSSM(nn.Module):
    def __init__(self, d_qk: int, d_v: int, N: int):
        super().__init__()
        self.N = N
        self.d_v = d_v
        self.proj_lam = nn.Linear(2 * d_qk, N)
        self.proj_P = nn.Linear(2 * d_qk, N * d_v)
        self.proj_O = nn.Linear(2 * d_qk, d_v * N)
        self.proj_dt = nn.Linear(2 * d_qk, 1)
        nn.init.zeros_(self.proj_lam.bias)
        nn.init.zeros_(self.proj_P.bias)
        nn.init.zeros_(self.proj_O.bias)
        nn.init.constant_(self.proj_dt.bias, -2.0)

    def forward(self, Q, K, V, chunk: int = 8):
        Bsz, T, _ = V.shape
        qk = torch.cat([Q, K], dim=-1)
        lam = F.softplus(self.proj_lam(qk))
        P = self.proj_P(qk).view(Bsz, T, self.N, self.d_v)
        O = self.proj_O(qk).view(Bsz, T, self.d_v, self.N)
        dt = F.softplus(self.proj_dt(qk))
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


def estimate_op_norm(model, Q, K, A, T, d_v, device, n_iter: int = 30, tol: float = 1e-3) -> float:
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
    converged = False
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
            converged = True
            break
        last = cur
        V = new_V.detach()
    for p, was_grad in zip(model.parameters(), saved_grad):
        p.requires_grad_(was_grad)
    return last
