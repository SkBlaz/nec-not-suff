from __future__ import annotations
import argparse
import json
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lm_spectrum import PROMPTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--T', type=int, default=256)
    p.add_argument('--out_dir', default='results/lm_cache')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tasks = json.load(open('results/lm_train_tasks.json'))
    needed = sorted({(t['model_name'], t['prompt_idx']) for t in tasks})
    print(f'Need {len(needed)} (model, prompt) pairs')

    by_model: dict[str, list[int]] = {}
    for m, pi in needed:
        by_model.setdefault(m, []).append(pi)

    for model_name, prompts in by_model.items():
        cache = os.path.join(args.out_dir, model_name.replace('/', '_') + '.npz')
        if os.path.exists(cache):
            print(f'[skip] {cache}')
            continue
        print(f'Loading {model_name}...')
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, attn_implementation='eager'
        ).to(args.device).eval()
        n_layer = getattr(model.config, 'num_hidden_layers',
                          getattr(model.config, 'n_layer', None))
        inputs = tokenizer(PROMPTS, return_tensors='pt', padding='max_length',
                           truncation=True, max_length=args.T)
        store: dict[str, np.ndarray] = {}
        for pi in sorted(set(prompts)):
            input_ids = inputs['input_ids'][pi:pi + 1].to(args.device)
            attention_mask = inputs['attention_mask'][pi:pi + 1].to(args.device)
            eff_T = int(attention_mask.sum().item())
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_attentions=True, output_hidden_states=True)
            for layer in range(n_layer):
                A = out.attentions[layer][0, :, :eff_T, :eff_T].float().cpu().numpy()
                store[f'A_p{pi}_L{layer}'] = A.astype(np.float32)
            h = out.hidden_states[0][0, :eff_T, :].float().cpu().numpy()
            store[f'h_p{pi}'] = h.astype(np.float32)
            print(f'  cached p={pi} eff_T={eff_T}')
        np.savez_compressed(cache, **store)
        print(f'  -> {cache}')
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
