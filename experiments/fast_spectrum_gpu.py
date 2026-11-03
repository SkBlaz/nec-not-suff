from __future__ import annotations
import numpy as np
import torch


@torch.no_grad()
def fast_spectrum_and_coherence_gpu(
    A: torch.Tensor,
    n_top: int,
    k_coh: int = 6,
    n_splits: int = 8,
    svd_mode: str = "exact",
    lowrank_oversample: int = 8,
    lowrank_niter: int = 2,
) -> tuple[np.ndarray, dict]:
    T = A.shape[0]
    splits = torch.linspace(max(1, T // 16), T - 2, n_splits).long().unique()
    s_top = torch.zeros(n_top, dtype=A.dtype, device=A.device)
    want_coherence = k_coh > 0
    Vts: list[torch.Tensor] = []
    sigma_k_per_split: list[float] = []
    for m_t in splits:
        m = int(m_t.item())
        block = A[m + 1:, :m + 1]
        if min(block.shape) <= 1:
            continue
        try:
            if svd_mode == "lowrank":
                q = min(min(block.shape), max(n_top, k_coh) + lowrank_oversample)
                U, S, V = torch.svd_lowrank(block, q=q, niter=lowrank_niter)
                Vh = V.T
            elif want_coherence:
                U, S, Vh = torch.linalg.svd(block, full_matrices=False)
            else:
                S = torch.linalg.svdvals(block)
        except Exception:
            continue
        kk = min(n_top, S.shape[0])
        s_top[:kk] = torch.maximum(s_top[:kk], S[:kk])
        if want_coherence:
            kc = min(k_coh, Vh.shape[0])
            V_past = Vh[:kc, :].T
            Vfull = torch.zeros((T, kc), dtype=A.dtype, device=A.device)
            Vfull[:m + 1, :kc] = V_past
            Qfull, _ = torch.linalg.qr(Vfull)
            Vts.append(Qfull)
            if S.shape[0] >= k_coh:
                sigma_k_per_split.append(float(S[k_coh - 1].item()))

    pair_cos: list[float] = []
    operator_overlaps: list[float] = []
    for i in range(len(Vts)):
        for j in range(i + 1, len(Vts)):
            kc = min(Vts[i].shape[1], Vts[j].shape[1])
            if kc == 0:
                continue
            M = Vts[i][:, :kc].T @ Vts[j][:, :kc]
            sigmas = torch.linalg.svdvals(M)
            pair_cos.append(float(sigmas[-1].item()))
            operator_overlaps.append(float(sigmas[0].item()))

    if pair_cos:
        median_cos = float(np.median(pair_cos))
        min_cos = float(np.min(pair_cos))
        max_overlap = float(np.max(operator_overlaps))
        median_overlap = float(np.median(operator_overlaps))
    else:
        median_cos = float('nan')
        min_cos = float('nan')
        max_overlap = float('nan')
        median_overlap = float('nan')
    beta_k = float(np.min(sigma_k_per_split)) if sigma_k_per_split else float('nan')

    return s_top.cpu().numpy(), dict(median_principal_cos=median_cos,
                                       min_principal_cos=min_cos,
                                       max_operator_overlap=max_overlap,
                                       median_operator_overlap=median_overlap,
                                       n_splits_used=len(Vts),
                                       n_pairs=len(pair_cos),
                                       beta_k=beta_k,
                                       svd_mode=svd_mode)
