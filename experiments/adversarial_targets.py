from __future__ import annotations
import numpy as np
import torch


def make_multiplicative_copy(T: int, d_v: int, K_lag: int, seed: int = 0):
    def f(V: torch.Tensor) -> torch.Tensor:
        B, T_, dv = V.shape
        assert T_ == T and dv == d_v
        Vshift = torch.zeros_like(V)
        if K_lag < T_:
            Vshift[:, K_lag:, :] = V[:, :T_ - K_lag, :]
        return V * Vshift
    f.linearization = lambda: np.zeros((T, T), dtype=np.float64)
    return f


def make_v_keyed_retrieve(T: int, d_v: int, n_keys: int = 8, seed: int = 0):
    tau = 0.5
    def f(V: torch.Tensor) -> torch.Tensor:
        B, T_, dv = V.shape
        assert T_ == T and dv == d_v
        memories = V[:, :n_keys, :]
        V_q = V[:, n_keys:, :]
        scores = torch.einsum('btd,bkd->btk', V_q, memories) / tau
        weights = torch.softmax(scores, dim=-1)
        Y_q = torch.einsum('btk,bkd->btd', weights, memories)
        Y = torch.cat([V[:, :n_keys, :], Y_q], dim=1)
        return Y
    def lin():
        A = np.zeros((T, T), dtype=np.float64)
        for t in range(min(n_keys, T)):
            A[t, t] = 1.0
        for t in range(n_keys, T):
            A[t, :n_keys] = 1.0 / n_keys
        return A
    f.linearization = lin
    return f


def make_v_gate(T: int, d_v: int, K_lag: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    c_np = rng.standard_normal(d_v).astype(np.float32)
    c_np = c_np / (np.linalg.norm(c_np) + 1e-9)
    def f(V: torch.Tensor) -> torch.Tensor:
        B, T_, dv = V.shape
        assert T_ == T and dv == d_v
        c = torch.tensor(c_np, device=V.device, dtype=V.dtype)
        Vshift = torch.zeros_like(V)
        if K_lag < T_:
            Vshift[:, K_lag:, :] = V[:, :T_ - K_lag, :]
        gate = torch.sigmoid(torch.einsum('btd,d->bt', V, c)).unsqueeze(-1)
        return gate * Vshift
    def lin():
        A = np.zeros((T, T), dtype=np.float64)
        for t in range(K_lag, T):
            A[t, t - K_lag] = 0.5
        return A
    f.linearization = lin
    return f


def linearize_target(f, T: int, d_v: int, n_probe: int = 256, device: str = 'cpu',
                     seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    Vs = torch.randn(n_probe, T, d_v, device=device)
    with torch.no_grad():
        Ys = f(Vs)
    A_per = np.zeros((d_v, T, T), dtype=np.float64)
    for c in range(d_v):
        Vc = Vs[:, :, c].cpu().numpy()
        Yc = Ys[:, :, c].cpu().numpy()
        for t in range(T):
            past = Vc[:, :t + 1]
            tgt = Yc[:, t]
            sol, *_ = np.linalg.lstsq(past, tgt, rcond=None)
            A_per[c, t, :t + 1] = sol
    A = A_per.mean(axis=0)
    return A


if __name__ == '__main__':
    import sys
    T, d_v = 128, 4
    f = make_multiplicative_copy(T, d_v, K_lag=8, seed=0)
    V = torch.randn(2, T, d_v)
    Y = f(V)
    print('multiplicative_copy', Y.shape, Y.norm().item())
    f2 = make_v_keyed_retrieve(T, d_v, n_keys=8, seed=0)
    Y2 = f2(V)
    print('v_keyed_retrieve', Y2.shape, Y2.norm().item())
    f3 = make_v_gate(T, d_v, K_lag=8, seed=0)
    Y3 = f3(V)
    print('v_gate', Y3.shape, Y3.norm().item())
