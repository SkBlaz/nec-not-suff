
LM_HF_REVISIONS="
gpt2=607a30d783dfa663caf39e06633721c8d4cfcd7e
EleutherAI/pythia-160m=50f5173d932e8e61f858120bcb800b97af589f46
gpt2-medium=6dcaa7a952f72f9298047fd5137cd6e4f05f41da
EleutherAI/pythia-410m=9879c9b5f8bea9051dcb0e68dff21493d67e9d4f
unsloth/Llama-3.2-1B=9535bd9b1d1dea6acafbdc4813b728796aeb28da
allenai/OLMo-1B-hf=aee7752d9c08ee4775e9b0091426d8410e8f6a89
EleutherAI/pythia-1.4b=fedc38a16eea3bd36a96b906d78d11d2ce18ed79
Zyphra/Zamba2-1.2B=6b05bf29d1bb4ca71a36d12f7da4d3120dcde7fe
Qwen/Qwen2.5-7B=d149729398750b98c0af14eb82c78cfe92750796
mistralai/Mistral-7B-v0.1=27d67f1b5f57dc0953326b2601d68371d40ea8da
NousResearch/Meta-Llama-3-8B=315b20096dc791d381d514deb5f8bd9c8d6d3061
HuggingFaceTB/SmolLM2-135M=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
"

LM_SMOKE_GPT=gpt2
LM_SMOKE_NEOX=EleutherAI/pythia-160m
LM_SMOKE_LLAMA=HuggingFaceTB/SmolLM2-135M

_lm_job() {
  local jobs=$1 out=$2 log=$3; shift 3
  local cmd="" a
  for a in "$@"; do cmd+="${cmd:+, }\"${a//\"/\\\"}\""; done
  printf '{"cmd": [%s], "log": "%s", "out": "%s"}\n' "$cmd" "$log" "$out" >> "$jobs"
}

_lm_dtype() { [[ "$DEVICE" == cuda ]] && echo bfloat16 || echo float32; }

_lm_first_gpu() { local g=${GPU_LIST:-0}; g=${g//,/ }; echo "${g%% *}"; }

_lm_offline() {
  if [[ -f results/hf_revisions.json ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  fi
}

_lm_models() {
  if [[ "$SMOKE" == 1 ]]; then
    echo "$LM_SMOKE_GPT $LM_SMOKE_NEOX $LM_SMOKE_LLAMA"
  else
    echo "gpt2 EleutherAI/pythia-160m gpt2-medium EleutherAI/pythia-410m" \
         "unsloth/Llama-3.2-1B allenai/OLMo-1B-hf EleutherAI/pythia-1.4b Zyphra/Zamba2-1.2B" \
         "Qwen/Qwen2.5-7B mistralai/Mistral-7B-v0.1 NousResearch/Meta-Llama-3-8B"
  fi
}

register_stage lm_prefetch cpu "Download pinned Hugging Face snapshots for all pretrained-model stages" 0
stage_lm_prefetch() {
  mkdir -p results
  LM_MODELS="$(_lm_models)" LM_HF_REVISIONS="$LM_HF_REVISIONS" py - <<'PY'
import json, os, pathlib
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

revs = dict(l.split("=", 1) for l in os.environ["LM_HF_REVISIONS"].split() if "=" in l)
patterns = ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*", "vocab*", "merges*"]
record = {}
for repo in os.environ["LM_MODELS"].split():
    rev = revs.get(repo, "main")
    try:
        path = snapshot_download(repo_id=repo, revision=rev, allow_patterns=patterns)
        if not any(p.suffix == ".safetensors" for p in pathlib.Path(path).rglob("*")):
            path = snapshot_download(repo_id=repo, revision=rev, allow_patterns=patterns + ["*.bin"])
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(f"{repo}: cannot download ({type(e).__name__}). Accept the model terms on "
                         f"https://huggingface.co/{repo} and export HF_TOKEN, then rerun.")
    sha = pathlib.Path(path).name
    refs = pathlib.Path(path).parents[1] / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(sha)
    record[repo] = {"requested": rev, "resolved": sha}
    print(f"{repo}: {sha}")
json.dump(record, open("results/hf_revisions.json", "w"), indent=1)
PY
}

register_stage lm_e3_spectra gpu "E3: per-head spectra of GPT-2 small/medium and Pythia-160m/410m (9,600 records)" 0.2
stage_lm_e3_spectra() ( _lm_offline
  local jobs=logs/lm_e3_jobs.jsonl; mkdir -p logs/lm; : > "$jobs"
  if [[ "$SMOKE" == 1 ]]; then
    local m; for m in $LM_SMOKE_GPT $LM_SMOKE_NEOX; do
      _lm_job "$jobs" "results/e3_lm/${m//\//_}.json" "logs/lm/e3_${m//\//_}.log" \
        python -u lm_spectrum.py --models "$m" --T 128 --n_top 32 --max-prompts 2 --out_dir results/e3_lm --device "$DEVICE"
    done
  else
    local m; for m in gpt2 EleutherAI/pythia-160m; do
      _lm_job "$jobs" "results/e3_lm/${m//\//_}.json" "logs/lm/e3_${m//\//_}.log" \
        python -u lm_spectrum.py --models "$m" --T 128 --n_top 32 --max-prompts 12 --out_dir results/e3_lm --device "$DEVICE"
    done
    for m in gpt2-medium EleutherAI/pythia-410m; do
      _lm_job "$jobs" "results/e3_lm_large/${m//\//_}.json" "logs/lm/e3_${m//\//_}.log" \
        python -u lm_spectrum.py --models "$m" --T 256 --n_top 64 --max-prompts 8 --out_dir results/e3_lm_large --device "$DEVICE"
    done
  fi
  gpu_jobs "$jobs"
)

register_stage lm_e3_tables cpu "E3: LM figures, results/e3_lm.csv, Table tab:lm, retrieval-channel proxy (App. E.2)" 0
stage_lm_e3_tables() {
  py plots_extended.py --e1-glob 'none/*' --e5-glob 'none/*' --e6-glob 'none/*' --e7-glob 'none/*'
  py lm_attention_table.py
  if [[ "$SMOKE" == 1 ]]; then
    py retrieval_channels_heuristic.py --inputs results/e3_lm/*.json
  else
    py retrieval_channels_heuristic.py
  fi
}

register_stage lm_e8_select cpu "E8: stratified LM-head cell selection (even prompts select, odd prompts train)" 0
stage_lm_e8_select() {
  py select_lm_cells.py
  if [[ "$SMOKE" == 1 ]]; then
    py - <<'PY'
import json
t = json.load(open("results/lm_train_tasks.json"))
json.dump(t[:2], open("results/lm_train_tasks.json", "w"), indent=2)
print(f"smoke: kept {min(2, len(t))} of {len(t)} tasks")
PY
  fi
}

register_stage lm_e8_cache gpu "E8: cache attention and hidden states for every selected (model, prompt)" 0.1
stage_lm_e8_cache() ( _lm_offline
  set -o pipefail
  local T=256; [[ "$SMOKE" == 1 ]] && T=128
  mkdir -p logs/lm
  CUDA_VISIBLE_DEVICES=$(_lm_first_gpu) py -u cache_lm_attention.py --T "$T" --device "$DEVICE" \
    2>&1 | tee logs/lm/e8_cache.log
)

_lm_e8_jobs() {
  local tasks=$1 outdir=$2 jobs=$3; shift 3
  local steps=8000; [[ "$SMOKE" == 1 ]] && steps=30
  TASKS="$tasks" OUTDIR="$outdir" JOBS="$jobs" STEPS="$steps" EXTRA="$*" py - <<'PY'
import json, os
tasks = json.load(open(os.environ["TASKS"]))
out_dir, extra = os.environ["OUTDIR"], os.environ["EXTRA"].split()
d_projs = [None]
if "--d_proj_sweep" in extra:
    extra.remove("--d_proj_sweep")
    d_projs = [4] if os.environ.get("SMOKE") == "1" else [4, 16, 32]
os.makedirs(out_dir, exist_ok=True); os.makedirs("logs/lm", exist_ok=True)
with open(os.environ["JOBS"], "w") as f:
    for t in tasks:
        for d in d_projs:
            fn = f"{t['model_name'].replace('/', '_')}_L{t['layer']}_H{t['head']}_p{t['prompt_idx']}_N{t['N']}"
            cmd = ["python", "-u", "train_lm_target.py", "--model_name", t["model_name"],
                   "--layer", str(t["layer"]), "--head", str(t["head"]), "--prompt_idx", str(t["prompt_idx"]),
                   "--N", str(t["N"]), "--T", str(t["T"]), "--d_v", "4",
                   "--steps", os.environ["STEPS"], "--batch", "32", "--quiet"] + extra
            if d is not None:
                fn += f"_d{d}"
                cmd += ["--d_proj", str(d), "--proj_seed", "0"]
            out = f"{out_dir}/{fn}.json"
            f.write(json.dumps({"cmd": cmd + ["--out", out], "log": f"logs/lm/{os.path.basename(out_dir)}_{fn}.log", "out": out}) + "\n")
PY
}

register_stage lm_e8_train gpu "E8: ValueLinearSSM surrogates on selected GPT-2/Pythia heads (57 runs)" 2.0
stage_lm_e8_train() ( _lm_offline
  _lm_e8_jobs results/lm_train_tasks.json results/lm_train logs/lm_e8_train_jobs.jsonl
  gpu_jobs logs/lm_e8_train_jobs.jsonl
)

register_stage lm_e8_sensitivity gpu "E8: gate-projection sensitivity, d_proj in {4,16,32} on 12 cells (36 runs)" 1.2
stage_lm_e8_sensitivity() ( _lm_offline
  py select_e9_sensitivity.py
  if [[ "$SMOKE" == 1 ]]; then
    py -c "import json;t=json.load(open('results/lm_train_sensitivity_tasks.json'));json.dump(t[:1],open('results/lm_train_sensitivity_tasks.json','w'))"
  fi
  _lm_e8_jobs results/lm_train_sensitivity_tasks.json results/lm_train_sensitivity logs/lm_e8_sens_jobs.jsonl --d_proj_sweep
  gpu_jobs logs/lm_e8_sens_jobs.jsonl
)

register_stage lm_e8_sai gpu "E8: SAI warm-start on the six tight-bucket GPT-2 cells" 0.2
stage_lm_e8_sai() ( _lm_offline
  local n=6; [[ "$SMOKE" == 1 ]] && n=1
  N_SAI=$n py - <<'PY'
import json, os
t = json.load(open("results/lm_train_tasks.json"))
gpt = [x for x in t if x["model_name"] == "gpt2" and x.get("bucket", "").startswith("tight")]
if not gpt:
    gpt = [x for x in t if x["model_name"] == "gpt2"] or t
json.dump(gpt[: int(os.environ["N_SAI"])], open("results/sai_lm_tasks.json", "w"), indent=2)
PY
  _lm_e8_jobs results/sai_lm_tasks.json results/sai_lm_train logs/lm_e8_sai_jobs.jsonl --init sai_readout
  gpu_jobs logs/lm_e8_sai_jobs.jsonl
)

register_stage lm_e8_smooth_heads gpu "E8 augmented: 72 fits on the 12 smoothest cached LM heads (App. C)" 1.5
stage_lm_e8_smooth_heads() ( _lm_offline
  set -o pipefail
  local args=(); mkdir -p logs/lm
  [[ "$SMOKE" == 1 ]] && args=(--n_cells 1 --N_list 2 --seeds 0 --steps 30)
  CUDA_VISIBLE_DEVICES=$(_lm_first_gpu) py -u r3_smooth_lm_target.py ${args[@]+"${args[@]}"} --device "$DEVICE" \
    2>&1 | tee logs/lm/e8_smooth.log
)

register_stage lm_modern_full_grid gpu "E11: complete layer/head/prompt grids for Llama-3.2-1B, OLMo-1B, Pythia-1.4B, Zamba2-1.2B (21,504 records)" 0.6
stage_lm_modern_full_grid() ( _lm_offline
  local jobs=logs/lm_full_grid_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm
  if [[ "$SMOKE" == 1 ]]; then
    _lm_job "$jobs" "results/full_grid_attention/${LM_SMOKE_LLAMA//\//_}.json" logs/lm/full_grid_smoke.log \
      python -u hf_attention_spectrum.py --model "$LM_SMOKE_LLAMA" --T 128 --max_prompts 2 \
      --out_dir results/full_grid_attention --device "$DEVICE" --dtype "$dt"
    log_info "smoke: Zamba2 skipped (no small Zamba2 checkpoint)"
  else
    local m; for m in unsloth/Llama-3.2-1B allenai/OLMo-1B-hf EleutherAI/pythia-1.4b; do
      _lm_job "$jobs" "results/full_grid_attention/${m//\//_}.json" "logs/lm/full_grid_${m//\//_}.log" \
        python -u hf_attention_spectrum.py --model "$m" --T 256 --out_dir results/full_grid_attention \
        --device "$DEVICE" --dtype "$dt"
    done
    _lm_job "$jobs" results/full_grid_zamba2/Zyphra_Zamba2-1.2B_attention.json logs/lm/full_grid_zamba2.log \
      python -u zamba2_attention_spectrum.py --model Zyphra/Zamba2-1.2B --T 192 --n_top 64 \
      --max-prompts 16 --head-stride 1 --out_dir results/full_grid_zamba2 --device "$DEVICE" --dtype "$dt"
  fi
  gpu_jobs "$jobs"
)

register_stage lm_nonllama_7b gpu "Non-Llama 7B+: Qwen2.5-7B (T<=256) and Mistral-7B (T<=512, 2 long prompts); 14,592 records; >=24 GB VRAM" 1.5
stage_lm_nonllama_7b() ( _lm_offline
  local jobs=logs/lm_7b_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm
  if [[ "$SMOKE" == 1 ]]; then
    _lm_job "$jobs" "results/nonllama_7b_attention/${LM_SMOKE_NEOX//\//_}.json" logs/lm/7b_smoke.log \
      python -u hf_attention_spectrum.py --model "$LM_SMOKE_NEOX" --T 128 --max_prompts 2 \
      --out_dir results/nonllama_7b_attention --device "$DEVICE" --dtype "$dt"
  else
    _lm_job "$jobs" results/nonllama_7b_attention/Qwen_Qwen2.5-7B.json logs/lm/7b_qwen.log \
      python -u hf_attention_spectrum.py --model Qwen/Qwen2.5-7B --T 256 \
      --out_dir results/nonllama_7b_attention --device "$DEVICE" --dtype "$dt"
    _lm_job "$jobs" results/nonllama_7b_attention/mistralai_Mistral-7B-v0.1.json logs/lm/7b_mistral.log \
      python -u hf_attention_spectrum.py --model mistralai/Mistral-7B-v0.1 --T 512 \
      --out_dir results/nonllama_7b_attention --device "$DEVICE" --dtype "$dt"
  fi
  gpu_jobs "$jobs"
)

register_stage lm_split_audit gpu "Exact-vs-sampled split audit: 24 GPT-2/Pythia records (T=128) + 48 modern records (T=192)" 0.4
stage_lm_split_audit() ( _lm_offline
  local jobs=logs/lm_split_jobs.jsonl; : > "$jobs"; mkdir -p logs/lm tables
  if [[ "$SMOKE" == 1 ]]; then
    _lm_job "$jobs" results/split_sampling_validation.json logs/lm/split_small.log \
      python -u validate_split_sampling.py --models "$LM_SMOKE_GPT" --T 64 --max-prompts 1 --max-layers 1 \
      --heads-per-layer 1 --device "$DEVICE"
    _lm_job "$jobs" results/split_sampling_smoke_T192.json logs/lm/split_modern.log \
      python -u validate_split_sampling.py --models "$LM_SMOKE_LLAMA" --T 64 --max-prompts 1 --max-layers 1 \
      --heads-per-layer 1 --device "$DEVICE" --out_json results/split_sampling_smoke_T192.json \
      --out_tex tables/split_sampling_smoke_T192.tex
    gpu_jobs "$jobs"
    py validate_split_sampling.py --from_json results/split_sampling_smoke_T192.json \
      --out_json results/split_sampling_headline_T192.json --out_tex tables/split_sampling_headline_T192.tex
    return
  fi
  _lm_job "$jobs" results/split_sampling_validation.json logs/lm/split_small.log \
    python -u validate_split_sampling.py --device "$DEVICE"
  local tag m extra
  for pair in llama1b:unsloth/Llama-3.2-1B olmo1b:allenai/OLMo-1B-hf pythia14:EleutherAI/pythia-1.4b zamba2:Zyphra/Zamba2-1.2B; do
    tag=${pair%%:*}; m=${pair#*:}; extra=()
    [[ $tag == zamba2 ]] && extra=(--trust-remote-code)
    _lm_job "$jobs" "results/split_sampling_${tag}_T192.json" "logs/lm/split_${tag}.log" \
      python -u validate_split_sampling.py --models "$m" --T 192 --max-prompts 2 --max-layers 3 \
      --heads-per-layer 2 --device "$DEVICE" ${extra[@]+"${extra[@]}"} \
      --out_json "results/split_sampling_${tag}_T192.json" --out_tex "tables/split_sampling_${tag}_T192.tex"
  done
  gpu_jobs "$jobs"
  py validate_split_sampling.py --from_json results/split_sampling_llama1b_T192.json \
    results/split_sampling_olmo1b_T192.json results/split_sampling_pythia14_T192.json \
    results/split_sampling_zamba2_T192.json \
    --out_json results/split_sampling_headline_T192.json --out_tex tables/split_sampling_headline_T192.tex
)

register_stage lm_long_context gpu "Task-conditioned long-context panel: Llama-3.2-1B, OLMo-1B, T in {256,512,1024} (13,824 records)" 0.4
stage_lm_long_context() ( _lm_offline
  local jobs=logs/lm_long_jobs.jsonl dt m; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm
  local models="unsloth/Llama-3.2-1B,allenai/OLMo-1B-hf" plan_args=()
  if [[ "$SMOKE" == 1 ]]; then
    models=$LM_SMOKE_LLAMA; plan_args=(--tasks needle --lengths 128 --examples-per-task 1)
  fi
  py create_long_context_plan.py --models "$models" ${plan_args[@]+"${plan_args[@]}"} --out_dir results/long_context
  for m in ${models//,/ }; do
    _lm_job "$jobs" "results/long_context/runs/${m//\//_}.json" "logs/lm/long_${m//\//_}.log" \
      python -u run_long_context_spectrum.py --plan results/long_context/plan.json --model "$m" \
      --out_dir results/long_context/runs --device "$DEVICE" --dtype "$dt"
  done
  gpu_jobs "$jobs"
)

register_stage lm_scale_8b gpu "Llama-3-8B scale-up: task-conditioned T<=1024 panel (9,216 records) + 24-record exact split audit; >=24 GB VRAM" 1.0
stage_lm_scale_8b() ( _lm_offline
  local jobs=logs/lm_8b_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm tables
  local m=NousResearch/Meta-Llama-3-8B plan_args=(--examples-per-task 1) audit_args=(--max_layers 2 --heads_per_layer 2)
  if [[ "$SMOKE" == 1 ]]; then
    m=$LM_SMOKE_LLAMA; plan_args=(--tasks needle --lengths 128 --examples-per-task 1)
    audit_args=(--max_T 128 --max_layers 1 --heads_per_layer 1)
  fi
  py create_long_context_plan.py --models "$m" ${plan_args[@]+"${plan_args[@]}"} --out_dir results/long_context_scale_8b
  _lm_job "$jobs" "results/long_context_scale_8b/runs/${m//\//_}.json" logs/lm/scale8b_panel.log \
    python -u run_long_context_spectrum.py --plan results/long_context_scale_8b/plan.json --model "$m" \
    --out_dir results/long_context_scale_8b/runs --device "$DEVICE" --dtype "$dt" --trust_remote_code
  gpu_jobs "$jobs"
  : > "$jobs"
  _lm_job "$jobs" results/long_context_scale_8b/split_sampling_audit.json logs/lm/scale8b_audit.log \
    python -u validate_long_context_split_sampling.py --plan results/long_context_scale_8b/plan.json \
    --models "$m" ${audit_args[@]+"${audit_args[@]}"} --device "$DEVICE" --dtype "$dt" --trust_remote_code \
    --out_json results/long_context_scale_8b/split_sampling_audit.json \
    --out_tex tables/long_context_scale_8b_split_sampling.tex
  gpu_jobs "$jobs"
)

register_stage lm_full_8b_4096 gpu "Full Llama-3-8B T=4096 panel (3,072 records, low-rank SVD) + 27-record high-accuracy estimator audit" 0.4
stage_lm_full_8b_4096() ( _lm_offline
  local jobs=logs/lm_4096_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm tables figures
  local m=NousResearch/Meta-Llama-3-8B len=4096 layers=all heads=all alayers=0,15,31 aheads=0,15,31 tasks=needle,kv,narrative
  if [[ "$SMOKE" == 1 ]]; then
    m=$LM_SMOKE_LLAMA; len=128; layers=0; heads=0; alayers=0; aheads=0; tasks=needle
  fi
  _lm_job "$jobs" results/full_long_context_8b_4096/records.json logs/lm/full4096.log \
    python -u run_selected_long_context_spectrum.py --model "$m" --lengths "$len" --tasks "$tasks" \
    --layers "$layers" --heads "$heads" --svd_mode lowrank --k_coh 0 \
    --out_json results/full_long_context_8b_4096/records.json \
    --out_tex tables/full_long_context_8b_4096_summary.tex \
    --figure figures/full_long_context_8b_4096_scaling.pdf --device "$DEVICE" --dtype "$dt" --trust_remote_code
  _lm_job "$jobs" results/lowrank_4096_audit/hi_q_records.json logs/lm/lowrank_audit.log \
    python -u run_selected_long_context_spectrum.py --model "$m" --lengths "$len" --tasks "$tasks" \
    --layers "$alayers" --heads "$aheads" --svd_mode lowrank --k_coh 0 \
    --lowrank_oversample 32 --lowrank_niter 6 \
    --out_json results/lowrank_4096_audit/hi_q_records.json \
    --out_tex tables/lowrank_4096_audit.tex --figure figures/lowrank_4096_audit.pdf \
    --device "$DEVICE" --dtype "$dt" --trust_remote_code
  gpu_jobs "$jobs"
)

register_stage lm_mech_interp gpu "Llama-3.2-1B mechanistic-interpretability head audit (512 heads)" 0.2
stage_lm_mech_interp() ( _lm_offline
  local jobs=logs/lm_mech_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm tables figures
  local args=(--model unsloth/Llama-3.2-1B)
  if [[ "$SMOKE" == 1 ]]; then
    args=(--model "$LM_SMOKE_LLAMA" --cache_json "results/full_grid_attention/${LM_SMOKE_LLAMA//\//_}.json"
          --induction_sequences 2 --n_boot 20)
  fi
  _lm_job "$jobs" results/mech_interp_head_audit.json logs/lm/mech_interp.log \
    python -u audit_mech_interp_heads.py ${args[@]+"${args[@]}"} --device "$DEVICE" --dtype "$dt" --trust_remote_code
  gpu_jobs "$jobs"
)

register_stage lm_robustness gpu "Modern robustness audit: full-grid outliers, causal controls (n=48), Llama-3.2-1B recompute (12+12)" 0.1
stage_lm_robustness() ( _lm_offline
  local jobs=logs/lm_robust_jobs.jsonl dt; dt=$(_lm_dtype); : > "$jobs"; mkdir -p logs/lm tables
  local args=(--control_n 48 --recompute_model unsloth/Llama-3.2-1B --recompute_samples 12)
  [[ "$SMOKE" == 1 ]] && args=(--control_n 2 --control_T 64 --recompute_model "$LM_SMOKE_LLAMA" --recompute_samples 1 --T 128)
  _lm_job "$jobs" results/modern_robustness_audit.json logs/lm/robustness.log \
    python -u audit_modern_robustness.py ${args[@]+"${args[@]}"} --device "$DEVICE" --dtype "$dt" \
    --out_json results/modern_robustness_audit.json --out_tex tables/modern_robustness_audits.tex
  gpu_jobs "$jobs"
)

register_stage lm_aggregate cpu "Aggregate pretrained-model records into paper tables and figures" 0
stage_lm_aggregate() {
  local have8b=0 have7b=0
  [[ -f results/long_context_scale_8b/plan.json ]] && have8b=1
  compgen -G "results/nonllama_7b_attention/*.json" > /dev/null && have7b=1

  py aggregate_full_grid_attention.py
  py aggregate_long_context.py
  if [[ $have8b == 1 ]]; then
    py aggregate_long_context.py \
      --plan results/long_context_scale_8b/plan.json \
      --runs 'results/long_context_scale_8b/runs/*.json' \
      --out_json results/long_context_scale_8b/summary.json \
      --out_csv results/long_context_scale_8b/summary.csv \
      --coverage_json results/long_context_scale_8b/coverage.json \
      --failures_json results/long_context_scale_8b/failures.json \
      --out_tex tables/long_context_scale_8b_summary.tex \
      --figure figures/long_context_scale_8b_length_scaling.pdf
  fi
  if [[ $have7b == 1 ]]; then
    py aggregate_nonllama_7b.py
    py audit_real_entropy.py
  fi
  py lowrank_4096_compare.py
  py threshold_calibration.py
  py aggregate_sai_warm_start.py
  if compgen -G "results/mamba_sweep/*.json" > /dev/null; then
    py generate_value_selective_tables.py
  else
    log_info "lm_aggregate: results/mamba_sweep missing; skipping generate_value_selective_tables.py"
  fi
  if [[ "$SMOKE" == 1 ]]; then
    log_info "lm_aggregate: smoke mode; skipping screen_rejection_rates/split_sampling_p95/prompt_dispersion"
    return 0
  fi
  py screen_rejection_rates.py
  py split_sampling_p95.py
  py prompt_dispersion.py
}
