from __future__ import annotations
import numpy as np


def causal_softmax(scores: np.ndarray) -> np.ndarray:
    T = scores.shape[0]
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = scores.copy()
    scores[mask] = -np.inf
    scores -= scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    e[mask] = 0.0
    Z = e.sum(axis=1, keepdims=True)
    return e / np.maximum(Z, 1e-30)


def build_target(
    family: str,
    T: int = 512,
    d: int = 8,
    K_mem: int = 64,
    R: float = 4.0,
    seed: int = 0,
    alpha: float | None = None,
) -> tuple:
    rng = np.random.default_rng(seed)
    if family == 'retrieval_clean':
        return build_target('retrieval', T=2 * K_mem, d=d, K_mem=K_mem, R=R, seed=seed)
    if family == 'smooth':
        phi = rng.uniform(0, 2 * np.pi, size=d)
        freqs = rng.uniform(0.5, 4.0, size=d) * 2 * np.pi / T
        t_idx = np.arange(T)[:, None]
        K_emb = np.cos(freqs[None, :] * t_idx + phi[None, :]) + 0.05 * rng.standard_normal((T, d))
        norms = np.linalg.norm(K_emb, axis=1, keepdims=True) + 1e-9
        K_emb = K_emb / norms * R
        Q_emb = K_emb.copy()
    elif family == 'retrieval':
        if K_mem <= d:
            G = rng.standard_normal((d, K_mem))
            Qmat, _ = np.linalg.qr(G)
            U = Qmat.T
        else:
            U = rng.standard_normal((K_mem, d))
            U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
        memories = R * U
        perm = rng.permutation(K_mem)
        K_emb = np.zeros((T, d))
        Q_emb = np.zeros((T, d))
        K_emb[:K_mem] = memories
        n_q = min(K_mem, T - K_mem)
        Q_emb[K_mem:K_mem + n_q] = memories[perm[:n_q]]
        for t in range(K_mem, K_mem + n_q):
            v = rng.standard_normal(d)
            K_emb[t] = R * v / (np.linalg.norm(v) + 1e-9)
        for t in range(K_mem + n_q, T):
            v = rng.standard_normal(d)
            K_emb[t] = R * v / (np.linalg.norm(v) + 1e-9)
            v = rng.standard_normal(d)
            Q_emb[t] = R * v / (np.linalg.norm(v) + 1e-9)
        for t in range(K_mem):
            v = rng.standard_normal(d)
            Q_emb[t] = R * v / (np.linalg.norm(v) + 1e-9)
    elif family == 'clustered':
        n_clusters = 4
        centers = rng.standard_normal((n_clusters, d))
        centers = R * centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9)
        assign = rng.integers(0, n_clusters, size=T)
        K_emb = centers[assign] + 0.05 * rng.standard_normal((T, d))
        norms = np.linalg.norm(K_emb, axis=1, keepdims=True) + 1e-9
        K_emb = K_emb / norms * R
        Q_emb = K_emb.copy()
    elif family == 'interp':
        _, _, A_smooth = build_target('smooth', T=T, d=d, R=R, seed=seed)
        _, _, A_retr = build_target('retrieval', T=T, d=d, K_mem=K_mem, R=R, seed=seed + 10000)
        A = 0.5 * A_smooth + 0.5 * A_retr
        return None, None, A
    elif family == 'alpha':
        if alpha is None:
            raise ValueError("'alpha' family requires alpha kwarg in [0, 1]")
        _, _, A_smooth = build_target('smooth', T=T, d=d, R=R, seed=seed)
        _, _, A_retr = build_target('retrieval', T=T, d=d, K_mem=K_mem, R=R, seed=seed + 10000)
        A = (1.0 - alpha) * A_smooth + alpha * A_retr
        return None, None, A
    else:
        raise ValueError(family)
    A = causal_softmax(Q_emb @ K_emb.T)
    return Q_emb, K_emb, A


def split_coherence(A: np.ndarray, k: int = 8, n_splits: int = 32) -> dict:
    T = A.shape[0]
    splits = np.linspace(max(1, T // 16), T - 2, n_splits, dtype=int)
    splits = np.unique(splits)
    bases: list[np.ndarray] = []
    for m in splits:
        block = A[m + 1:, :m + 1]
        if min(block.shape) <= 1:
            continue
        Vt = np.linalg.svd(block, full_matrices=False)[2]
        kk = min(k, Vt.shape[0], Vt.shape[1])
        V_past = Vt[:kk, :].T
        Vfull = np.zeros((T, kk))
        Vfull[:m + 1, :kk] = V_past
        Q_, _ = np.linalg.qr(Vfull)
        bases.append(Q_)
    if len(bases) < 2:
        return dict(median_principal_cos=float('nan'), min_principal_cos=float('nan'),
                    n_splits_used=len(bases))
    pair_cos: list[float] = []
    operator_overlaps: list[float] = []
    for i in range(len(bases)):
        for j in range(i + 1, len(bases)):
            kk = min(bases[i].shape[1], bases[j].shape[1])
            if kk == 0:
                continue
            M = bases[i][:, :kk].T @ bases[j][:, :kk]
            sigmas = np.linalg.svd(M, compute_uv=False)
            pair_cos.append(float(sigmas[-1]))
            operator_overlaps.append(float(sigmas[0]))
    pair_cos.sort()
    operator_overlaps.sort()
    return dict(
        median_principal_cos=float(np.median(pair_cos)),
        min_principal_cos=float(np.min(pair_cos)),
        max_operator_overlap=float(np.max(operator_overlaps)),
        median_operator_overlap=float(np.median(operator_overlaps)),
        n_splits_used=len(bases),
        n_pairs=len(pair_cos),
    )


def semiseparable_spectrum(A: np.ndarray, n_top: int = 128, n_splits: int | None = None) -> np.ndarray:
    T = A.shape[0]
    if n_splits is None:
        max_splits = 64
        all_splits = np.arange(max(1, T // 16), T - 1)
        if len(all_splits) <= max_splits:
            splits = all_splits
        else:
            splits = np.linspace(max(1, T // 16), T - 2, max_splits, dtype=int)
    else:
        splits = np.linspace(max(1, T // 16), T - 2, n_splits, dtype=int)
    s = np.zeros(n_top)
    for m in splits:
        block = A[m + 1:, :m + 1]
        if min(block.shape) == 0:
            continue
        sigmas = np.linalg.svd(block, compute_uv=False)
        k = min(n_top, len(sigmas))
        s[:k] = np.maximum(s[:k], sigmas[:k])
    return s
