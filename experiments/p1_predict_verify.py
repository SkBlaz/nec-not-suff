from __future__ import annotations
import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

from model import ValueLinearSSM
from repro_utils import json_ready, safe_gap_close, set_reproducible


_CAL_PARAGRAPHS = [
    "The Industrial Revolution, which began in Great Britain in the late 18th century, transformed agrarian, handicraft economies into ones dominated by industry and machine manufacturing. Innovations in textile production, iron working, and steam power drove rapid urbanisation and the growth of factory towns across Europe and the United States, with profound and lasting effects on labour, family structure, and the global distribution of wealth.",
    "In quantum mechanics, the wavefunction encodes the probability amplitude of finding a particle in a given state, with the Born rule giving the connection to measurable probabilities. Heisenberg's uncertainty principle imposes fundamental limits on the joint precision of conjugate observables, while the Schrodinger equation governs the deterministic evolution of the wavefunction in the absence of measurement.",
    "Machine learning models trained on large corpora often exhibit surprising emergent abilities at scale, including in-context learning, chain-of-thought reasoning, and zero-shot generalization. These behaviours are not explicitly programmed but arise from the interplay between model capacity, training data composition, and optimisation, raising new questions about reliability, interpretability, and the alignment of model behaviour with human values.",
    "The mitochondrion, often called the powerhouse of the cell, generates most of the cell's supply of adenosine triphosphate through the citric acid cycle and oxidative phosphorylation. Each mitochondrion contains its own circular genome inherited from the maternal line, a feature that has made mitochondrial DNA a critical tool in tracing human evolutionary history and population genetics.",
    "Following the publication of Charles Darwin's On the Origin of Species in 1859, the theory of evolution by natural selection became the unifying principle of modern biological thought. The synthesis with Mendelian genetics in the 20th century, and later with molecular biology, established the framework now known as the Modern Evolutionary Synthesis, which continues to be refined by discoveries in epigenetics, evolutionary developmental biology, and genomics.",
    "Ancient Roman aqueducts carried fresh water across deserts and valleys to densely populated cities, using a slow and steady gravity flow over distances exceeding fifty kilometres. Roman engineers achieved astonishingly precise gradients of less than a metre per kilometre over long stretches, and their bridges, tunnels, and inverted siphons remain landmarks of pre-industrial civil engineering.",
    "The Fourier transform decomposes a function of time into its constituent frequencies, providing a fundamental tool for analysis of signals, images, and physical phenomena. Variants such as the discrete Fourier transform and the fast Fourier transform algorithm of Cooley and Tukey enabled efficient computation on digital hardware, transforming fields from radar processing to structural biology.",
    "Plate tectonics describes the slow movement of large segments of the Earth's lithosphere, accounting for continental drift, mountain building, earthquakes, and volcanic activity. The theory was assembled in the 1960s from disparate evidence including seafloor spreading at mid-ocean ridges, paleomagnetic stripes, and the close geological match between continents on opposite sides of the Atlantic.",
    "In computer architecture, a cache hierarchy reduces the average memory access time by storing copies of frequently accessed data in progressively faster storage levels. The locality of reference principle, both temporal and spatial, allows even modest caches to dramatically lower memory traffic, and modern processors invest substantial silicon area in coherency protocols, prefetchers, and victim caches.",
    "The Krebs cycle, also known as the citric acid cycle, is a series of chemical reactions used by all aerobic organisms to release stored energy through oxidation of acetyl coenzyme A. Each turn of the cycle yields three molecules of NADH, one of FADH2, and one of GTP, feeding the electron transport chain and ultimately the synthesis of ATP that powers virtually every cellular process.",
    "Throughout the Renaissance, artists such as Leonardo da Vinci and Michelangelo applied principles of perspective, anatomy, and classical proportion to redefine European visual culture. Their workshops trained generations of apprentices in techniques of fresco, oil painting, and bronze casting that diffused across the continent and shaped the iconography of religion, politics, and humanism for centuries.",
    "The CAP theorem states that any networked shared-data system can provide only two of the following three guarantees at any time: consistency, availability, and partition tolerance. In modern cloud systems, where partitions are an empirical reality rather than a hypothetical edge case, designers must choose between strong consistency at the cost of availability, or eventual consistency models that allow continued operation under partition.",
]

_EVAL_PARAGRAPHS = [
    "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape, formed when massive stars collapse at the end of their life cycles. Beyond the event horizon the laws of general relativity predict a singularity of infinite curvature, although a complete description likely requires a quantum theory of gravity that physicists have so far failed to construct.",
    "Photosynthesis converts solar energy into chemical energy stored in glucose, releasing oxygen as a byproduct and forming the basis of nearly all life on Earth. The light-dependent reactions occur in the thylakoid membranes of chloroplasts, while the Calvin cycle fixes carbon dioxide in the stroma, and together they sustain the global carbon cycle on which terrestrial ecosystems depend.",
    "The Roman Empire reached its greatest territorial extent under Trajan in the early second century, encompassing lands from Britain in the west to Mesopotamia in the east. Roman law, Latin literature, civic infrastructure, and engineering practice persisted long after the political collapse of the western empire, profoundly influencing the legal systems, languages, and architecture of medieval and modern Europe.",
    "In information theory, entropy quantifies the expected amount of information contained in a message, with applications in data compression, cryptography, and channel coding. Shannon's source coding theorem establishes entropy as the lower bound on lossless compression, while the noisy channel coding theorem characterises the fundamental capacity of communication channels in the presence of noise.",
    "Glaciers advance and retreat in response to changes in climate, leaving behind moraines and other erosional features that record millennia of geological and atmospheric history. Ice cores drilled from polar glaciers preserve trapped air bubbles and isotopic signatures that allow reconstruction of past temperatures, greenhouse gas concentrations, and volcanic events spanning hundreds of thousands of years.",
    "Modern cryptographic protocols rely on hard mathematical problems such as integer factorization or discrete logarithms; quantum algorithms threaten several of these assumptions. Lattice-based, code-based, and hash-based schemes are among the leading candidates for post-quantum cryptography, currently undergoing standardisation processes intended to secure communications against future quantum adversaries.",
    "Tropical cyclones, called hurricanes in the Atlantic and typhoons in the western Pacific, draw their energy from warm ocean water and can cause widespread coastal devastation. Their intensity is influenced by sea surface temperatures, vertical wind shear, and atmospheric humidity, and the warming oceans of recent decades are correlated with an increased frequency of the most intense storms.",
    "The Periodic Table organizes chemical elements by atomic number and recurring chemical properties, predicting bonding behaviour and revealing patterns first noted by Mendeleev. The modern arrangement reflects the underlying quantum mechanical structure of atoms, with electronic configurations explaining periodicity, the noble gases' inertness, and the trends in electronegativity, atomic radius, and ionisation energy across the table.",
]

CALIBRATION_TEXTS = _CAL_PARAGRAPHS
EVAL_TEXTS = _EVAL_PARAGRAPHS


def load_texts_file(path: str, max_texts: int | None = None) -> list[str]:
    if not path:
        return []
    with open(path, encoding='utf-8') as f:
        raw = f.read()
    ext = os.path.splitext(path)[1].lower()
    texts: list[str] = []
    if ext == '.json':
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get('texts', data.get('data', []))
        for item in data:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict) and item.get('text'):
                texts.append(str(item['text']))
    elif ext == '.jsonl':
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict) and item.get('text'):
                    texts.append(str(item['text']))
            except json.JSONDecodeError:
                texts.append(line)
    else:
        texts = [x.strip() for x in re.split(r'\n\s*\n', raw) if x.strip()]
    texts = [t.replace('\x00', '').strip() for t in texts if t.strip()]
    if max_texts is not None and max_texts > 0:
        texts = texts[:max_texts]
    if not texts:
        raise ValueError(f'No texts loaded from {path}')
    return texts


def select_texts(default_texts: list[str], path: str | None,
                 max_texts: int | None = None) -> list[str]:
    if path:
        return load_texts_file(path, max_texts=max_texts)
    if max_texts is not None and max_texts > 0:
        return default_texts[:max_texts]
    return default_texts


def select_calibration_eval_texts(cal_path: str | None, eval_path: str | None,
                                  cal_max: int | None, eval_max: int | None
                                  ) -> tuple[list[str], list[str]]:
    if cal_path and eval_path and os.path.abspath(cal_path) == os.path.abspath(eval_path):
        texts = load_texts_file(cal_path)
        n_cal = cal_max if cal_max and cal_max > 0 else max(1, min(12, len(texts) // 2))
        cal = texts[:n_cal]
        ev = texts[n_cal:]
        if eval_max is not None and eval_max > 0:
            ev = ev[:eval_max]
        if not ev:
            raise ValueError(f'{cal_path} does not contain enough texts for a held-out eval split')
        return cal, ev
    return (
        select_texts(CALIBRATION_TEXTS, cal_path, max_texts=cal_max),
        select_texts(EVAL_TEXTS, eval_path, max_texts=eval_max),
    )


def per_head_diagnostic(model_name: str, threshold: float = 0.1
                        ) -> tuple[np.ndarray, np.ndarray]:
    safe = model_name.replace('/', '_')
    candidates = [
        f'results/e3_lm_T384/{safe}.json',
        f'results/e3_lm_T256/{safe}.json',
        f'results/e3_lm_large/{safe}.json',
        f'results/e3_lm/{safe}.json',
    ]
    rec_path = None
    for c in candidates:
        if os.path.exists(c):
            rec_path = c
            break
    if rec_path is None:
        raise FileNotFoundError(f'No E3 spectrum cache for {model_name}')
    data = json.load(open(rec_path))
    n_layer = data['n_layer']
    n_head = data['n_head']
    by_lh: dict[tuple[int, int], list[dict]] = {}
    for r in data['records']:
        by_lh.setdefault((r['layer'], r['head']), []).append(r)
    j_thr = np.full((n_layer, n_head), -1, dtype=np.int32)
    coh = np.full((n_layer, n_head), np.nan, dtype=np.float32)
    for (li, hi), recs in by_lh.items():
        js = []
        cohs = []
        for r in recs:
            spec = np.asarray(r['spectrum'], dtype=np.float64)
            sigma1 = max(spec[0], 1e-12)
            ratio = spec / sigma1
            mask = ratio <= threshold
            if mask.any():
                js.append(int(np.argmax(mask) + 1))
            else:
                js.append(int(spec.shape[0]))
            cohs.append(float(r.get('coherence_median', np.nan)))
        j_thr[li, hi] = int(np.median(js))
        coh[li, hi] = float(np.nanmedian(cohs))
    return j_thr, coh


def predict_widths(j_thr: np.ndarray, slack: int, N_floor: int, N_cap: int
                   ) -> np.ndarray:
    return np.clip(j_thr + slack, N_floor, N_cap).astype(np.int32)


def proportional_widths(j_thr: np.ndarray, total_budget: int,
                         N_floor: int, N_cap: int) -> np.ndarray:
    j = np.maximum(j_thr.astype(np.float64), 0.5)
    raw = j / j.sum() * total_budget
    raw = np.clip(np.round(raw).astype(np.int32), N_floor, N_cap)
    diff = total_budget - int(raw.sum())
    if diff != 0:
        order = np.argsort(j, kind="stable") if diff > 0 else np.argsort(-j, kind="stable")
        for i in order:
            if diff == 0:
                break
            new = raw[i] + (1 if diff > 0 else -1)
            if N_floor <= new <= N_cap:
                raw[i] = new
                diff += -1 if diff > 0 else 1
    return raw


def uniform_widths(N_per_head: int, n_head: int) -> np.ndarray:
    return np.full(n_head, int(N_per_head), dtype=np.int32)


class _Capture:
    def __init__(self, head_dim: int, n_head: int, scaling: float):
        self.head_dim = head_dim
        self.n_head = n_head
        self.scaling = scaling
        self.q: list[torch.Tensor] = []
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self.y: list[torch.Tensor] = []

    def hook_attention(self, attn_module: nn.Module):
        orig_forward = attn_module.forward
        head_dim = self.head_dim
        n_head = self.n_head
        scaling = self.scaling
        cap = self

        def patched(hidden_states, attention_mask=None, layer_past=None,
                    position_embeddings=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, n_head, 3 * head_dim)
            qkv = attn_module.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
            q, k, v = qkv.chunk(3, dim=-1)
            cos, sin = position_embeddings
            q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
            B, H, T, Dh = q_rot.shape
            scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scaling
            mask = torch.triu(torch.ones(T, T, device=hidden_states.device,
                                         dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float('-inf'))
            A = F.softmax(scores, dim=-1)
            ctx = torch.matmul(A, v)
            cap.q.append(q_rot[0].detach().cpu())
            cap.k.append(k_rot[0].detach().cpu())
            cap.v.append(v[0].detach().cpu())
            cap.y.append(ctx[0].detach().cpu())
            attn_output = ctx.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_module.dense(attn_output)
            return attn_output, A

        attn_module.forward = patched
        return orig_forward


def train_per_head_surrogate(
        Qs: list[torch.Tensor], Ks: list[torch.Tensor],
        Vs: list[torch.Tensor], Ys: list[torch.Tensor],
        N: int, d_qk_proj: int = 16, steps: int = 800,
        lr: float = 3e-3, device: str = 'cuda', seed: int = 0,
        max_retries: int = 3,
        ) -> tuple[ValueLinearSSM, dict]:
    head_dim = Qs[0].shape[-1]
    d_v = Vs[0].shape[-1]
    d_qk = min(d_qk_proj, head_dim)

    g = torch.Generator(device='cpu').manual_seed(seed)
    Qproj_W = torch.randn(head_dim, d_qk, generator=g) / math.sqrt(head_dim)
    Kproj_W = torch.randn(head_dim, d_qk, generator=g) / math.sqrt(head_dim)
    Qproj_W = Qproj_W.to(device)
    Kproj_W = Kproj_W.to(device)

    Qs_d = [q.to(device) for q in Qs]
    Ks_d = [k.to(device) for k in Ks]
    Vs_d = [v.to(device) for v in Vs]
    Ys_d = [y.to(device) for y in Ys]
    n_prompts = len(Qs)

    cur_lr = lr
    losses_final: list[float] = []
    model: ValueLinearSSM | None = None
    for attempt in range(max_retries):
        fork_devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(seed + attempt)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + attempt)
            model = ValueLinearSSM(d_qk=d_qk, d_v=d_v, N=N).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cur_lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        losses: list[float] = []
        nanned = False
        for step in range(steps):
            i = step % n_prompts
            Q_full, K_full, V_full, Y_full = Qs_d[i], Ks_d[i], Vs_d[i], Ys_d[i]
            q = Q_full @ Qproj_W
            k = K_full @ Kproj_W
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            q_in = q.unsqueeze(0)
            k_in = k.unsqueeze(0)
            v_in = V_full.unsqueeze(0)
            y_in = Y_full.unsqueeze(0)
            y_hat = model(q_in, k_in, v_in)
            loss = (y_hat - y_in).pow(2).mean()
            if not torch.isfinite(loss):
                nanned = True
                break
            opt.zero_grad()
            loss.backward()
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
        if not nanned and losses and np.isfinite(losses[-1]):
            losses_final = losses
            break
        cur_lr *= 0.5

    if not losses_final:
        losses_final = [float('nan')]

    final_loss = float(np.mean(losses_final[-50:]))
    return model, dict(Qproj_W=Qproj_W.cpu(), Kproj_W=Kproj_W.cpu(),
                       d_qk=d_qk, N=N, d_v=d_v, final_loss=final_loss,
                       lr_used=cur_lr,
                       loss_trajectory=losses_final[::max(1, len(losses_final) // 50)])


class SurrogateAttention(nn.Module):
    def __init__(self, original_attn: nn.Module,
                 ssms: list[ValueLinearSSM],
                 q_projs: list[torch.Tensor],
                 k_projs: list[torch.Tensor],
                 head_dim: int, n_head: int, scaling: float,
                 output_clip: float = 32.0):
        super().__init__()
        self.original_query_key_value = original_attn.query_key_value
        self.original_dense = original_attn.dense
        self.ssms = nn.ModuleList(ssms)
        self.register_buffer('q_proj_stack', torch.stack(q_projs))
        self.register_buffer('k_proj_stack', torch.stack(k_projs))
        self.head_dim = head_dim
        self.n_head = n_head
        self.scaling = scaling
        self.output_clip = output_clip

    def forward(self, hidden_states, attention_mask=None, layer_past=None,
                position_embeddings=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        B, T = input_shape
        hidden_shape = (*input_shape, self.n_head, 3 * self.head_dim)
        qkv = self.original_query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        per_head_outputs = []
        for h in range(self.n_head):
            qh = q_rot[:, h, :, :]
            kh = k_rot[:, h, :, :]
            vh = v[:, h, :, :]
            qh_proj = qh @ self.q_proj_stack[h]
            kh_proj = kh @ self.k_proj_stack[h]
            qh_proj = qh_proj / (qh_proj.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            kh_proj = kh_proj / (kh_proj.norm(dim=-1, keepdim=True) + 1e-6) * 4.0
            yh = self.ssms[h](qh_proj, kh_proj, vh)
            yh = torch.nan_to_num(yh, nan=0.0, posinf=0.0, neginf=0.0)
            yh = torch.clamp(yh, -self.output_clip, self.output_clip)
            per_head_outputs.append(yh)
        y = torch.stack(per_head_outputs, dim=1)
        y = y.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        out = self.original_dense(y)
        return out, None


def compute_perplexity(model, tokenizer, texts: list[str],
                        max_T: int = 256, device: str = 'cuda',
                        verbose: bool = False) -> tuple[float, list[float]]:
    model.eval()
    losses = []
    for text in texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=max_T)
        input_ids = enc['input_ids'].to(device)
        attn_mask = enc['attention_mask'].to(device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=input_ids)
        ll = float(out.loss.item())
        losses.append(ll)
        if verbose:
            print(f'    text len={int(attn_mask.sum().item())}: loss={ll:.4f}')
    finite = [l for l in losses if np.isfinite(l)]
    if not finite:
        return float('nan'), losses
    avg = float(np.mean(finite))
    return float(np.exp(avg)), losses


def run_one(args):
    repro = set_reproducible(args.seed, deterministic=not args.nondeterministic)
    device = args.device
    calibration_texts, eval_texts = select_calibration_eval_texts(
        args.calibration_texts_file, args.eval_texts_file,
        args.calibration_max_texts, args.eval_max_texts,
    )
    print(f'Using {len(calibration_texts)} calibration texts and {len(eval_texts)} eval texts')
    print(f'Loading {args.model_name}...')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=torch.float32, attn_implementation='eager'
    ).to(device).eval()
    n_layer = model.config.num_hidden_layers
    n_head = model.config.num_attention_heads
    head_dim = model.config.hidden_size // n_head
    print(f'  n_layer={n_layer}  n_head={n_head}  head_dim={head_dim}')

    j_thr, coh = per_head_diagnostic(args.model_name)
    layer_idx = args.layer
    j_thr_layer = j_thr[layer_idx]
    coh_layer = coh[layer_idx]

    N_pred = predict_widths(j_thr_layer, slack=args.slack,
                            N_floor=args.N_floor, N_cap=args.N_cap)
    total_pred = int(N_pred.sum())
    avg_per_head = max(1, int(round(total_pred / n_head)))
    N_unif = uniform_widths(avg_per_head, n_head)
    target_budget = int(N_unif.sum())
    N_prop = proportional_widths(j_thr_layer, total_budget=target_budget,
                                  N_floor=args.N_floor, N_cap=args.N_cap)
    N_upper = uniform_widths(int(N_pred.max()), n_head)
    print(f'Layer {layer_idx}: j_thr={j_thr_layer.tolist()}')
    print(f'   N_pred={N_pred.tolist()}  total={total_pred}')
    print(f'   N_prop={N_prop.tolist()}  total={int(N_prop.sum())}')
    print(f'   N_unif={int(N_unif[0])} (total={int(N_unif.sum())})')
    print(f'   N_upper={int(N_upper[0])} (total={int(N_upper.sum())})')

    cap = _Capture(head_dim=head_dim, n_head=n_head,
                    scaling=1.0 / math.sqrt(head_dim))
    original_attn = model.gpt_neox.layers[layer_idx].attention
    orig_forward = cap.hook_attention(original_attn)
    print('Capturing calibration...')
    for text in calibration_texts:
        enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_T)
        input_ids = enc['input_ids'].to(device)
        attn_mask = enc['attention_mask'].to(device)
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attn_mask,
                      use_cache=False)
    original_attn.forward = orig_forward
    print(f'  captured {len(cap.q)} prompts; T range '
          f'[{min(q.shape[1] for q in cap.q)}, {max(q.shape[1] for q in cap.q)}]')

    ppl_full, ppl_full_per = compute_perplexity(model, tokenizer, eval_texts,
                                                  max_T=args.max_T, device=device)
    print(f'PPL full (original)={ppl_full:.4f}')

    def train_layer_surrogates(N_per_head: np.ndarray, tag: str) -> dict:
        ssms = []
        q_projs = []
        k_projs = []
        per_head_info = []
        for h in range(n_head):
            Qs = [q[h] for q in cap.q]
            Ks = [k[h] for k in cap.k]
            Vs = [v[h] for v in cap.v]
            Ys = [y[h] for y in cap.y]
            t0 = time.time()
            ssm, info = train_per_head_surrogate(
                Qs, Ks, Vs, Ys, N=int(N_per_head[h]),
                d_qk_proj=args.d_qk_proj,
                steps=args.steps, lr=args.lr,
                device=device, seed=args.seed,
            )
            ssms.append(ssm)
            q_projs.append(info['Qproj_W'].to(device))
            k_projs.append(info['Kproj_W'].to(device))
            per_head_info.append(dict(N=int(N_per_head[h]),
                                       j_thr=int(j_thr_layer[h]),
                                       coh=float(coh_layer[h]),
                                       final_loss=info['final_loss'],
                                       wall=time.time() - t0))
            if h % 4 == 0:
                print(f'  [{tag}] head {h}/{n_head} N={int(N_per_head[h])} '
                      f'loss={info["final_loss"]:.4e}')
        return dict(ssms=ssms, q_projs=q_projs, k_projs=k_projs,
                    per_head_info=per_head_info)

    print('Training PREDICT (clip j_0.1+slack) surrogates...')
    surr_pred = train_layer_surrogates(N_pred, 'predict')
    print('Training PROP (proportional, equal total) surrogates...')
    surr_prop = train_layer_surrogates(N_prop, 'prop')
    print('Training UNIFORM surrogates...')
    surr_unif = train_layer_surrogates(N_unif, 'uniform')
    print('Training UPPER surrogates...')
    surr_upper = train_layer_surrogates(N_upper, 'upper')

    def swap_in(s):
        sa = SurrogateAttention(original_attn,
                                 ssms=s['ssms'],
                                 q_projs=s['q_projs'],
                                 k_projs=s['k_projs'],
                                 head_dim=head_dim, n_head=n_head,
                                 scaling=1.0 / math.sqrt(head_dim))
        sa = sa.to(device).eval()
        model.gpt_neox.layers[layer_idx].attention = sa

    swap_in(surr_pred)
    ppl_predict, ppl_predict_per = compute_perplexity(
        model, tokenizer, eval_texts, max_T=args.max_T, device=device)
    swap_in(surr_prop)
    ppl_prop, ppl_prop_per = compute_perplexity(
        model, tokenizer, eval_texts, max_T=args.max_T, device=device)
    swap_in(surr_unif)
    ppl_uniform, ppl_uniform_per = compute_perplexity(
        model, tokenizer, eval_texts, max_T=args.max_T, device=device)
    swap_in(surr_upper)
    ppl_upper, ppl_upper_per = compute_perplexity(
        model, tokenizer, eval_texts, max_T=args.max_T, device=device)
    model.gpt_neox.layers[layer_idx].attention = original_attn

    gap_close, gap_status = safe_gap_close(ppl_uniform, ppl_prop, ppl_full)

    out = dict(
        model_name=args.model_name,
        layer=layer_idx,
        n_head=n_head,
        head_dim=head_dim,
        max_T=args.max_T,
        calibration_texts_file=args.calibration_texts_file,
        eval_texts_file=args.eval_texts_file,
        plan_hash=args.plan_hash,
        job_hash=args.job_hash,
        reproducibility=repro,
        n_calibration_texts=len(calibration_texts),
        n_eval_texts=len(eval_texts),
        steps=args.steps,
        lr=args.lr,
        slack=args.slack,
        d_qk_proj=args.d_qk_proj,
        N_floor=args.N_floor, N_cap=args.N_cap,
        j_thr_layer=j_thr_layer.tolist(),
        coh_layer=coh_layer.tolist(),
        N_predict=N_pred.tolist(),
        N_prop=N_prop.tolist(),
        N_uniform=N_unif.tolist(),
        N_upper=N_upper.tolist(),
        total_state_predict=int(total_pred),
        total_state_prop=int(N_prop.sum()),
        total_state_uniform=int(N_unif.sum()),
        total_state_upper=int(N_upper.sum()),
        ppl_full=float(ppl_full),
        ppl_predict=float(ppl_predict),
        ppl_prop=float(ppl_prop),
        ppl_uniform=float(ppl_uniform),
        ppl_upper=float(ppl_upper),
        ppl_full_per=ppl_full_per,
        ppl_predict_per=ppl_predict_per,
        ppl_prop_per=ppl_prop_per,
        ppl_uniform_per=ppl_uniform_per,
        ppl_upper_per=ppl_upper_per,
        gap_close_prop_vs_uniform_at_same_total=gap_close,
        gap_close_status=gap_status,
        per_head_pred=surr_pred['per_head_info'],
        per_head_prop=surr_prop['per_head_info'],
        per_head_unif=surr_unif['per_head_info'],
        per_head_upper=surr_upper['per_head_info'],
    )
    safe = args.model_name.replace('/', '_')
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f'{safe}_L{layer_idx}.json')
    with open(out_path, 'w') as f:
        json.dump(json_ready(out), f, indent=2, allow_nan=False)
    print(f'Saved {out_path}')
    print(f'  PPL  full={ppl_full:.3f}  predict={ppl_predict:.3f}  '
          f'prop={ppl_prop:.3f}  uniform={ppl_uniform:.3f}  upper={ppl_upper:.3f}')
    print(f'  total state  predict={total_pred}  prop={int(N_prop.sum())}  '
          f'uniform={int(N_unif.sum())}  upper={int(N_upper.sum())}')
    print(f'  gap-close (prop vs uniform at equal total): {gap_close:.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='EleutherAI/pythia-160m')
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--max_T', type=int, default=128)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--slack', type=int, default=2)
    p.add_argument('--N_floor', type=int, default=2)
    p.add_argument('--N_cap', type=int, default=64)
    p.add_argument('--d_qk_proj', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir', default='results/p1_predict_verify')
    p.add_argument('--calibration_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--eval_texts_file', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--calibration_max_texts', type=int, default=0)
    p.add_argument('--eval_max_texts', type=int, default=0)
    p.add_argument('--plan_hash', default=None)
    p.add_argument('--job_hash', default=None)
    p.add_argument('--nondeterministic', action='store_true',
                   help='Permit nondeterministic CUDA kernels and TF32 for exploratory speed runs.')
    args = p.parse_args()
    run_one(args)


if __name__ == '__main__':
    main()
