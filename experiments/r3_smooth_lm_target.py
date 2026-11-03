from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from model import ValueLinearSSM, estimate_op_norm
from fast_spectrum_gpu import fast_spectrum_and_coherence_gpu


def _cache_prompts(model_name: str) -> set[int]:
    cache = f"results/lm_cache/{model_name.replace('/', '_')}.npz"
    if not os.path.exists(cache):
        return set()
    npz = np.load(cache)
    import re
    prompts = set()
    for f in npz.files:
        m = re.match(r'A_p(\d+)_L0$', f)
        if m:
            prompts.add(int(m.group(1)))
    return prompts


def select_smooth_cells(spec_csv: str, n_cells: int = 16,
                          j_min: int = 13, coh_max: float = 0.3) -> pd.DataFrame:
    df = pd.read_csv(spec_csv)
    smooth = df[(df['j_10pct'] >= j_min) & (df['coherence_median'] < coh_max)].copy()
    keep_mask = []
    cache_index: dict[str, set[int]] = {}
    for _, r in smooth.iterrows():
        m = r['model']
        if m not in cache_index:
            cache_index[m] = _cache_prompts(m)
        keep_mask.append(int(r['prompt_idx']) in cache_index[m])
    smooth = smooth[keep_mask]
    print(f"select_smooth_cells: {len(smooth)} cells with cached attention")
    if len(smooth) > n_cells:
        smooth = smooth.sort_values('j_10pct', ascending=False).head(n_cells)
    return smooth.copy().reset_index(drop=True)


def get_attention_from_cache(model_name: str, prompt_idx: int, layer: int,
                              head: int, T: int, d_proj: int = 8,
                              proj_seed: int = 0):
    cache = f"results/lm_cache/{model_name.replace('/', '_')}.npz"
    if not os.path.exists(cache):
        return None
    npz = np.load(cache)
    key_A = f'A_p{prompt_idx}_L{layer}'
    if key_A not in npz.files:
        return None
    A_all = npz[key_A]
    if head >= A_all.shape[0]:
        return None
    h = npz[f'h_p{prompt_idx}']
    rng = np.random.default_rng(proj_seed)
    d_model = h.shape[1]
    R = rng.standard_normal((d_model, d_proj)).astype(np.float32) / np.sqrt(d_model)
    QK = h @ R
    QK = QK / (np.linalg.norm(QK, axis=1, keepdims=True) + 1e-9) * 4.0
    Tcap = min(T, A_all.shape[1])
    return QK[:Tcap].copy(), QK[:Tcap].copy(), A_all[head, :Tcap, :Tcap]


def train_one(Q, K, A, N: int, d_v: int = 4, steps: int = 6000,
                lr: float = 3e-3, batch: int = 32, seed: int = 0,
                device: str = 'cuda') -> tuple[float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    T = A.shape[0]
    Q_t = torch.from_numpy(Q).float().to(device)
    K_t = torch.from_numpy(K).float().to(device)
    A_t = torch.from_numpy(A).float().to(device)

    ssm = ValueLinearSSM(d_qk=Q.shape[1], d_v=d_v, N=N).to(device)
    opt = torch.optim.AdamW(ssm.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    for step in range(steps):
        v = torch.randn(batch, T, d_v, device=device) / float(np.sqrt(d_v))
        target = torch.einsum('ts,bsd->btd', A_t, v)
        Qb = Q_t.unsqueeze(0).expand(batch, -1, -1)
        Kb = K_t.unsqueeze(0).expand(batch, -1, -1)
        pred = ssm(Qb, Kb, v)
        loss = ((pred - target) ** 2).mean()
        if not torch.isfinite(loss):
            return float('nan'), float('nan')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ssm.parameters(), 1.0)
        opt.step()
        if step == steps - 1:
            print(f"    step {step:5d} loss {loss.item():.3e} t {time.time()-t0:.1f}s")

    op_err = float(estimate_op_norm(ssm, Q, K, A, T, d_v, device, n_iter=200))
    final_loss = float(loss.item())
    return op_err, final_loss


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--spec_csv', default='results/e3_lm.csv')
    p.add_argument('--out_dir', default='results/r3_smooth_lm')
    p.add_argument('--n_cells', type=int, default=12)
    p.add_argument('--N_list', default='2,4,8')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--seeds', default='0,1')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cells = select_smooth_cells(args.spec_csv, n_cells=args.n_cells)
    print(f"selected {len(cells)} smooth cells:")
    for i, c in cells.iterrows():
        print(f"  {c['model']} L{c['layer']} h{c['head']} p{c['prompt_idx']} "
              f"j10={c['j_10pct']:.0f} coh={c['coherence_median']:.3e}")

    Ns = [int(x) for x in args.N_list.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]

    rows: list[dict] = []
    for ci, c in cells.iterrows():
        info = get_attention_from_cache(c['model'], int(c['prompt_idx']),
                                          int(c['layer']), int(c['head']),
                                          int(c['T']))
        if info is None:
            print(f"  [skip] no cache for cell {ci}")
            continue
        Q, K, A = info
        T = A.shape[0]
        for N in Ns:
            k_use = max(2, min(N, 16))
            A_t_diag = torch.from_numpy(A).float().to(args.device)
            s_top, coh_info = fast_spectrum_and_coherence_gpu(
                A_t_diag, n_top=N + 4, k_coh=k_use, n_splits=12)
            s_Np1 = float(s_top[N]) if N < len(s_top) else 0.0
            beta_k = float(coh_info.get('beta_k', float('nan')))
            coh_med = float(coh_info.get('median_principal_cos', float('nan')))
            coh_min = float(coh_info.get('min_principal_cos', float('nan')))
            bound_classical = s_Np1
            bound_coh_min = max(s_Np1, beta_k * float(np.sqrt(max(0.0, 1 - coh_min**2))))
            bound_coh_med = max(s_Np1, beta_k * float(np.sqrt(max(0.0, 1 - coh_med**2))))
            for seed in seeds:
                print(f"  cell {ci} model={c['model']} L{c['layer']} h{c['head']} N={N} seed={seed}")
                op_err, final_loss = train_one(Q, K, A, N=N, steps=args.steps,
                                                  seed=seed, device=args.device)
                rows.append(dict(
                    model=c['model'], layer=int(c['layer']), head=int(c['head']),
                    prompt_idx=int(c['prompt_idx']), T=T, N=N, k_coh=k_use,
                    j_10pct=float(c['j_10pct']),
                    s_Np1=s_Np1, beta_k=beta_k,
                    coh_med=coh_med, coh_min=coh_min,
                    bound_classical=bound_classical,
                    bound_coh_min=bound_coh_min,
                    bound_coh_med=bound_coh_med,
                    achieved=op_err, final_loss=final_loss, seed=seed,
                    steps=args.steps,
                    ratio_classical=op_err / max(bound_classical, 1e-12),
                    ratio_coh_min=op_err / max(bound_coh_min, 1e-12),
                    ratio_coh_med=op_err / max(bound_coh_med, 1e-12),
                    tightening_min=bound_coh_min / max(bound_classical, 1e-12),
                    tightening_med=bound_coh_med / max(bound_classical, 1e-12),
                ))
                pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'results.csv'),
                                              index=False)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(args.out_dir, 'results.csv'), index=False)
    if rows:
        print(f"\nFINAL SUMMARY ({len(rows)} runs):")
        print(f"  median ratio (classical):     {df_out['ratio_classical'].median():.2f}")
        print(f"  median ratio (coh, worst):    {df_out['ratio_coh_min'].median():.2f}")
        print(f"  median ratio (coh, median):   {df_out['ratio_coh_med'].median():.2f}")
        print(f"  median tightening (worst):    {df_out['tightening_min'].median():.2f}x")
        print(f"  median tightening (median):   {df_out['tightening_med'].median():.2f}x")
        print(f"  max tightening (median):      {df_out['tightening_med'].max():.2f}x")


if __name__ == '__main__':
    main()
