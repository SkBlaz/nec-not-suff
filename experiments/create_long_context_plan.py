from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any


def parse_csv(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_int_csv(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def make_prompt_specs(tasks: list[str], lengths: list[int], examples_per_task: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for target_T in lengths:
            for example_idx in range(examples_per_task):
                rows.append(dict(
                    prompt_id=f"{task}_T{target_T}_e{example_idx}",
                    task=task,
                    target_T=target_T,
                    example_idx=example_idx,
                    split="diagnostic",
                ))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="unsloth/Llama-3.2-1B,allenai/OLMo-1B-hf")
    p.add_argument("--tasks", default="needle,kv,narrative")
    p.add_argument("--lengths", default="256,512,1024")
    p.add_argument("--examples-per-task", type=int, default=2)
    p.add_argument("--n_top", type=int, default=64)
    p.add_argument("--k_coh", type=int, default=6)
    p.add_argument("--n_splits", type=int, default=12)
    p.add_argument("--out_dir", default="results/long_context")
    args = p.parse_args()

    models = parse_csv(args.models)
    tasks = parse_csv(args.tasks)
    lengths = parse_int_csv(args.lengths)
    prompt_specs = make_prompt_specs(tasks, lengths, args.examples_per_task)
    jobs = []
    for model in models:
        jobs.append(dict(
            job_id=model.replace("/", "_"),
            model=model,
            prompt_ids=[p["prompt_id"] for p in prompt_specs],
            command=[
                "uv", "run", "python", "run_long_context_spectrum.py",
                "--plan", os.path.join(args.out_dir, "plan.json"),
                "--model", model,
                "--out_dir", os.path.join(args.out_dir, "runs"),
            ],
        ))

    os.makedirs(args.out_dir, exist_ok=True)
    plan = dict(
        protocol="long_context_task_conditioned_spectrum_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        claim_scope=(
            "Complete layer/head coverage for every declared model and prompt. "
            "The spectra use sampled split positions; exact split validation is "
            "reported separately."
        ),
        primary_questions=[
            "Does j_tau grow with context length on task-conditioned inputs?",
            "Do retrieval-shaped contexts produce higher p95 effective rank than narrative filler?",
            "Do modern 1B-class checkpoints remain rank-feasible at longer short-to-mid contexts?",
        ],
        models=models,
        tasks=tasks,
        lengths=lengths,
        examples_per_task=args.examples_per_task,
        prompt_specs=prompt_specs,
        n_top=args.n_top,
        k_coh=args.k_coh,
        n_splits=args.n_splits,
        expected_model_jobs=len(jobs),
        expected_prompt_cells=len(models) * len(prompt_specs),
        jobs=jobs,
    )
    with open(os.path.join(args.out_dir, "plan.json"), "w") as f:
        json.dump(plan, f, indent=2)
    with open(os.path.join(args.out_dir, "jobs.jsonl"), "w") as f:
        for job in jobs:
            f.write(json.dumps(job) + "\n")
    print(f"wrote {args.out_dir}/plan.json")
    print(f"wrote {args.out_dir}/jobs.jsonl ({len(jobs)} model jobs)")
    print(f"declared prompt cells: {len(models)} x {len(prompt_specs)} = {len(models) * len(prompt_specs)}")


if __name__ == "__main__":
    main()
