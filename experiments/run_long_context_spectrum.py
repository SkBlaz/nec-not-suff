from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fast_spectrum_gpu import fast_spectrum_and_coherence_gpu


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def encode(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def repeated_to_length(piece: list[int], n: int) -> list[int]:
    if n <= 0:
        return []
    if not piece:
        return [0] * n
    reps = (n + len(piece) - 1) // len(piece)
    return (piece * reps)[:n]


def task_tokens(tokenizer: Any, task: str, target_T: int, example_idx: int) -> tuple[list[int], dict[str, Any]]:
    bos = [tokenizer.bos_token_id] if getattr(tokenizer, "bos_token_id", None) is not None else []
    filler = encode(
        tokenizer,
        " The archive contains ordinary background sentences about science, history, "
        "software, biology, and engineering. Most details are distractors.",
    )
    if task == "needle":
        answer = f"CODE-{target_T}-{example_idx}"
        needle = encode(tokenizer, f" The secret retrieval code is {answer}.")
        question = encode(tokenizer, " Question: what is the secret retrieval code? Answer:")
        fixed = bos + needle + question
        before = int(max(0, target_T - len(fixed)) * 0.45)
        after = max(0, target_T - len(fixed) - before)
        ids = bos + repeated_to_length(filler, before) + needle + repeated_to_length(filler, after) + question
        meta = dict(answer=answer, needle_token_position=len(bos) + before)
    elif task == "kv":
        target_key = f"key_{example_idx}_target"
        target_value = f"value_{target_T}_{example_idx}"
        pairs_text = " ".join(
            f" key_{example_idx}_{i} maps to value_{i}_{target_T}."
            for i in range(12)
        )
        pairs = encode(tokenizer, pairs_text + f" {target_key} maps to {target_value}.")
        question = encode(tokenizer, f" Query: what value maps to {target_key}? Answer:")
        fixed = bos + pairs + question
        before = int(max(0, target_T - len(fixed)) * 0.25)
        after = max(0, target_T - len(fixed) - before)
        ids = bos + repeated_to_length(filler, before) + pairs + repeated_to_length(filler, after) + question
        meta = dict(answer=target_value, target_key=target_key)
    elif task == "narrative":
        opening = encode(tokenizer, f" This is document {example_idx} at target length {target_T}.")
        ending = encode(tokenizer, " The document ends with a short summary request. Summary:")
        fixed = bos + opening + ending
        middle = max(0, target_T - len(fixed))
        ids = bos + opening + repeated_to_length(filler, middle) + ending
        meta = dict(answer=None)
    else:
        raise ValueError(f"unknown task: {task}")

    if len(ids) < target_T:
        ids = ids + repeated_to_length(filler, target_T - len(ids))
    if len(ids) > target_T:
        ids = ids[:target_T]
    return ids[:target_T], meta


def load_model(model_name: str, args: argparse.Namespace) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype_from_name(args.dtype),
        attn_implementation="eager",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    return tokenizer, model


def run(args: argparse.Namespace) -> str:
    plan = json.load(open(args.plan))
    model_name = args.model
    if model_name not in plan["models"]:
        raise ValueError(f"{model_name} is not in declared plan models: {plan['models']}")

    os.makedirs(args.out_dir, exist_ok=True)
    safe = model_name.replace("/", "_")
    out_path = os.path.join(args.out_dir, f"{safe}.json")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"[skip] {out_path}")
        return out_path

    tokenizer, model = load_model(model_name, args)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    n_layer = None
    n_head = None
    t0 = time.time()
    for p_idx, spec in enumerate(plan["prompt_specs"]):
        try:
            ids, task_meta = task_tokens(tokenizer, spec["task"], int(spec["target_T"]), int(spec["example_idx"]))
            input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
            attention_mask = torch.ones_like(input_ids)
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_attentions=True, use_cache=False)
            attns = tuple(a for a in (out.attentions or ()) if a is not None)
            if not attns:
                raise RuntimeError("model did not return attention tensors")
            if n_layer is None:
                n_layer = len(attns)
                n_head = int(attns[0].shape[1])
                print(f"{model_name}: layers={n_layer} heads={n_head}")
            T = int(spec["target_T"])
            for layer, A_layer_raw in enumerate(attns):
                A_layer = A_layer_raw.float()[0]
                for head in range(A_layer.shape[0]):
                    A = A_layer[head, :T, :T].contiguous()
                    spectrum, coh = fast_spectrum_and_coherence_gpu(
                        A,
                        n_top=int(plan["n_top"]),
                        k_coh=int(plan["k_coh"]),
                        n_splits=int(plan["n_splits"]),
                    )
                    records.append(dict(
                        model=model_name,
                        prompt_index=p_idx,
                        prompt_id=spec["prompt_id"],
                        task=spec["task"],
                        target_T=int(spec["target_T"]),
                        example_idx=int(spec["example_idx"]),
                        layer=int(layer),
                        head=int(head),
                        T=T,
                        spectrum=[float(x) for x in spectrum.tolist()],
                        sigma1=float(spectrum[0]),
                        coherence_median=float(coh.get("median_principal_cos", float("nan"))),
                        coherence_min=float(coh.get("min_principal_cos", float("nan"))),
                        n_splits_used=int(coh.get("n_splits_used", 0)),
                        task_meta=task_meta,
                    ))
            print(f"  {model_name} {spec['prompt_id']}: records={len(records)} wall={time.time() - t0:.1f}s")
        except Exception as exc:
            failures.append(dict(model=model_name, prompt_index=p_idx, prompt_spec=spec, error=str(exc)))
            print(f"[failure] {model_name} {spec.get('prompt_id')}: {exc}")

    expected = int(n_layer or 0) * int(n_head or 0) * len(plan["prompt_specs"])
    result = dict(
        protocol=plan["protocol"],
        model=model_name,
        records=records,
        failures=failures,
        n_layer=n_layer,
        n_head=n_head,
        n_prompts=len(plan["prompt_specs"]),
        expected_records=expected,
        complete_layer_head_prompt_grid=(len(records) == expected and not failures),
        n_splits=plan["n_splits"],
        n_top=plan["n_top"],
        k_coh=plan["k_coh"],
    )
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"wrote {out_path} ({len(records)}/{expected} records, failures={len(failures)})")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out_dir", default="results/long_context/runs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
