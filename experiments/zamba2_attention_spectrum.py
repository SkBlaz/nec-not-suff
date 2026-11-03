from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from fast_spectrum_gpu import fast_spectrum_and_coherence_gpu
from lm_spectrum import PROMPTS


@torch.no_grad()
def run_zamba2_attention(
    name: str,
    T: int,
    n_top: int,
    max_prompts: int,
    device: str,
    out_dir: str,
    head_stride: int = 2,
    dtype: str = "bfloat16",
) -> str:
    print(f"=== zamba2 attention {name} (T={T}, max_prompts={max_prompts}) ===")
    os.makedirs(out_dir, exist_ok=True)
    safe = name.replace("/", "_")
    out_path = os.path.join(out_dir, f"{safe}_attention.json")
    if os.path.exists(out_path):
        print(f"[skip] {out_path}")
        return out_path

    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    cfg.use_mamba_kernels = False
    cfg.output_attentions = True
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name,
        config=cfg,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    layer_types = list(getattr(model.config, "layers_block_type", []))
    hybrid_layers = [i for i, t in enumerate(layer_types) if t == "hybrid"]
    print(f"  n_layer={len(layer_types)}, hybrid_layers={hybrid_layers}")

    inputs = tokenizer(
        PROMPTS,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=T,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    min_T = max(64, T // 2)
    keep = attention_mask.sum(dim=1) >= min_T
    input_ids = input_ids[keep][:max_prompts]
    attention_mask = attention_mask[keep][:max_prompts]

    records: list[dict] = []
    t0 = time.time()
    for p in range(input_ids.shape[0]):
        ids = input_ids[p : p + 1]
        am = attention_mask[p : p + 1]
        eff_T = int(am.sum().item())
        out = model(input_ids=ids, attention_mask=am, use_cache=False, output_attentions=True)
        attns = out.attentions or ()
        for attn_idx, A_layer in enumerate(attns):
            if A_layer is None:
                continue
            layer = hybrid_layers[attn_idx] if attn_idx < len(hybrid_layers) else attn_idx
            A_layer = A_layer.float()[0]
            for head in range(0, A_layer.shape[0], head_stride):
                A = A_layer[head, :eff_T, :eff_T].contiguous()
                s_top, coh = fast_spectrum_and_coherence_gpu(
                    A, n_top=n_top, k_coh=6, n_splits=12
                )
                records.append(
                    dict(
                        model=name,
                        layer=layer,
                        layer_type="zamba2_hybrid_attention",
                        head=head,
                        prompt_idx=p,
                        T=eff_T,
                        spectrum=[float(x) for x in s_top.tolist()],
                        sigma1=float(s_top[0]),
                        coherence_median=float(coh.get("median_principal_cos", float("nan"))),
                        coherence_min=float(coh.get("min_principal_cos", float("nan"))),
                    )
                )
        print(f"  prompt {p}: {len(attns)} attention tensors, walltime {time.time() - t0:.1f}s")

    with open(out_path, "w") as f:
        json.dump(
            {
                "records": records,
                "model": name,
                "n_layer": len(layer_types),
                "hybrid_layers": hybrid_layers,
                "layer_types": layer_types,
            },
            f,
        )
    print(f"  -> {out_path} ({len(records)} records)")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Zyphra/Zamba2-1.2B")
    p.add_argument("--T", type=int, default=192)
    p.add_argument("--n_top", type=int, default=32)
    p.add_argument("--max-prompts", type=int, default=4)
    p.add_argument("--head-stride", type=int, default=4)
    p.add_argument("--out_dir", default="results/e16_zamba2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()
    run_zamba2_attention(
        args.model,
        T=args.T,
        n_top=args.n_top,
        max_prompts=args.max_prompts,
        device=args.device,
        out_dir=args.out_dir,
        head_stride=args.head_stride,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
