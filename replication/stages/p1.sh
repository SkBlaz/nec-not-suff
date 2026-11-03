
if [[ "${SMOKE:-0}" == 1 ]]; then
  P1_LLAMA=hf-internal-testing/tiny-random-LlamaForCausalLM
  P1_PYTHIA=EleutherAI/pythia-14m
  P1_PYTHIA_LAYERS=(0 1)
  P1_PYTHIA_BUDGET_LAYERS=(0)
  P1_PYTHIA_BUDGETS=8,12
  P1_LLAMA_LAYERS=(0 1)
  P1_LLAMA_NS=(2)
  P1_CURVE_LAYERS=(0)
  P1_CURVE_NS=1,2
  P1_SEEDS=(0)
  P1_SEED_NS=2
  P1_STEPS_PILOT=5
  P1_STEPS=5
  P1_PREREG_ARGS=(--n-high 1 --n-control 1 --uniform-Ns 2 --seeds 0 --steps 5)
  P1_LARGE_TEXTS=24 P1_LARGE_CAL=8
  P1_LARGE_PYTHIA_LAYERS=(0)
  P1_LARGE_PYTHIA_BUDGETS=8,12
  P1_LARGE_PYTHIA_SEEDS=(0)
else
  P1_LLAMA=unsloth/Llama-3.2-1B
  P1_PYTHIA=EleutherAI/pythia-160m
  P1_PYTHIA_LAYERS=(0 1 2 3 4 5 6 7 8 9 10 11)
  P1_PYTHIA_BUDGET_LAYERS=(4 8 9 11 7 6 2 5 1 3)
  P1_PYTHIA_BUDGETS=36,60,84,108,144
  P1_LLAMA_LAYERS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
  P1_LLAMA_NS=(2 4)
  P1_CURVE_LAYERS=(0 11 5 7)
  P1_CURVE_NS=1,2,3,4,6
  P1_SEEDS=(0 1 2 3 4)
  P1_SEED_NS=2,3,4,6
  P1_STEPS_PILOT=800
  P1_STEPS=
  P1_PREREG_ARGS=()
  P1_LARGE_TEXTS=320 P1_LARGE_CAL=64
  P1_LARGE_PYTHIA_LAYERS=(4 8)
  P1_LARGE_PYTHIA_BUDGETS=36,60,84,108,144
  P1_LARGE_PYTHIA_SEEDS=(0 1 2)
fi
P1_BUILTIN=(--calibration_texts_file "" --eval_texts_file "")
P1_HELDOUT=data/heldout/wikitext2_valid_p1.jsonl
P1_LARGE=data/heldout/wikitext_test_p1_large.jsonl
P1_LARGE_CAL_FILE=data/heldout/wikitext_test_p1_large_calib.jsonl
P1_LARGE_EVAL_FILE=data/heldout/wikitext_test_p1_large_eval.jsonl

_p1_steps() { if [[ -n "$P1_STEPS" ]]; then echo "$P1_STEPS"; else echo "$1"; fi; }
_p1_safe() { echo "${1//\//_}"; }
_p1_jq() { local s=${1//\\/\\\\}; s=${s//\"/\\\"}; printf '"%s"' "$s"; }
_p1_job() {
  local file=$1 out=$2 log=$3 a parts=()
  shift 3
  for a in "$@"; do parts+=("$(_p1_jq "$a")"); done
  local IFS=,
  printf '{"cmd":[%s],"log":%s,"out":%s}\n' "${parts[*]}" "$(_p1_jq "$log")" "$(_p1_jq "$out")" >> "$file"
}
_p1_jobfile() { mkdir -p logs/p1 jobs; : > "jobs/$1.jsonl"; echo "jobs/$1.jsonl"; }
_p1_offline() { [[ "${SMOKE:-0}" == 1 ]] || _lm_offline; }

register_stage p1_heldout_data cpu "E12: rebuild the 64-text WikiText-2 validation file (byte-identical)" 0
stage_p1_heldout_data() {
  py prepare_heldout_eval.py --hf-raw-config wikitext-2-raw-v1 --hf-split validation \
    --out "$P1_HELDOUT" --max-texts 64 --min-chars 900
}

_p1_ensure_diag_cache() {
  py lm_spectrum.py --models "$P1_PYTHIA" --T 384 --max-prompts 4 \
    --out_dir results/e3_lm_T384 --device "$DEVICE"
}
register_stage p1_diag_cache gpu "E12: Pythia spectrum cache (results/e3_lm_T384)" 0.05
stage_p1_diag_cache() { _p1_offline; _p1_ensure_diag_cache; }

register_stage p1_pythia_pilot gpu "E12: Pythia-160m 12-layer predict-then-verify pilot" 1.0
stage_p1_pythia_pilot() {
  _p1_offline
  local f L s; f=$(_p1_jobfile p1_pythia_pilot); s=$(_p1_safe "$P1_PYTHIA")
  for L in "${P1_PYTHIA_LAYERS[@]}"; do
    _p1_job "$f" "results/p1_predict_verify/${s}_L${L}.json" "logs/p1/L${L}.log" \
      python -u p1_predict_verify.py --model_name "$P1_PYTHIA" --layer "$L" --max_T 256 \
      --steps "$(_p1_steps "$P1_STEPS_PILOT")" --slack 2 --d_qk_proj 16 --lr 1e-3 \
      --device "$DEVICE" "${P1_BUILTIN[@]}"
  done
  gpu_jobs "$f"
}

register_stage p1_pythia_budget gpu "E12: Pythia-160m budget sweeps (10 layers x 5 budgets)" 1.0
stage_p1_pythia_budget() {
  _p1_offline
  local f L s; f=$(_p1_jobfile p1_pythia_budget); s=$(_p1_safe "$P1_PYTHIA")
  for L in "${P1_PYTHIA_BUDGET_LAYERS[@]}"; do
    _p1_job "$f" "results/p1_predict_verify/${s}_L${L}_budget.json" "logs/p1/L${L}_budget.log" \
      python -u p1_budget_sweep.py --model_name "$P1_PYTHIA" --layer "$L" \
      --budgets "$P1_PYTHIA_BUDGETS" --max_T 256 --steps "$(_p1_steps 500)" --lr 1e-3 \
      --device "$DEVICE" "${P1_BUILTIN[@]}"
  done
  gpu_jobs "$f"
}

register_stage p1_llama_cells gpu "E12: Llama-3.2-1B 16 layers x uniform N in {2,4}" 1.4
stage_p1_llama_cells() {
  _p1_offline
  local f L N floor s; f=$(_p1_jobfile p1_llama_cells); s=$(_p1_safe "$P1_LLAMA")
  for L in "${P1_LLAMA_LAYERS[@]}"; do
    for N in "${P1_LLAMA_NS[@]}"; do
      floor=$(( N == 2 ? 1 : 2 ))
      _p1_job "$f" "results/p1_predict_verify/${s}_L${L}_N${N}.json" "logs/p1/llama_L${L}_N${N}.log" \
        python -u p1_llama.py --model_name "$P1_LLAMA" --layer "$L" --uniform_N "$N" \
        --N_floor "$floor" --max_T 256 --steps "$(_p1_steps 400)" --lr 1e-3 \
        --device "$DEVICE" "${P1_BUILTIN[@]}"
    done
  done
  gpu_jobs "$f"
}

register_stage p1_llama_curves gpu "E12: Llama-3.2-1B budget curves, layers 0/11/5/7 (Fig. p1-curves)" 2.5
stage_p1_llama_curves() {
  _p1_offline
  local f L s; f=$(_p1_jobfile p1_llama_curves); s=$(_p1_safe "$P1_LLAMA")
  for L in "${P1_CURVE_LAYERS[@]}"; do
    _p1_job "$f" "results/p1_predict_verify/${s}_L${L}_curve.json" "logs/p1/llama_L${L}_curve.log" \
      python -u p1_llama_budget_curve.py --model_name "$P1_LLAMA" --layer "$L" \
      --Ns "$P1_CURVE_NS" --max_T 256 --steps "$(_p1_steps 400)" --device "$DEVICE" "${P1_BUILTIN[@]}"
  done
  gpu_jobs "$f"
}

register_stage p1_llama_seeds gpu "E12: Llama-3.2-1B layer-0 budget curve, 5 seeds (Table p1-seeds-l0)" 0.8
stage_p1_llama_seeds() {
  _p1_offline
  local f S s; f=$(_p1_jobfile p1_llama_seeds); s=$(_p1_safe "$P1_LLAMA")
  mkdir -p logs/p1_seeds
  for S in "${P1_SEEDS[@]}"; do
    _p1_job "$f" "results/p1_seeds_per/seed${S}/${s}_L0_curve_seeds.json" "logs/p1_seeds/seed${S}.log" \
      python -u p1_llama_seeds.py --model_name "$P1_LLAMA" --layer 0 --Ns "$P1_SEED_NS" \
      --seeds "$S" --max_T 256 --steps "$(_p1_steps 400)" --out_dir "results/p1_seeds_per/seed${S}" \
      --device "$DEVICE" "${P1_BUILTIN[@]}"
  done
  gpu_jobs "$f"
}

register_stage p1_preregister_plan cpu "E12: freeze the prospective held-out panel (layer selection + jobs)" 0
stage_p1_preregister_plan() {
  _p1_offline
  local models="$P1_LLAMA,$P1_PYTHIA"
  py p1_preregister.py --models "$models" --eval_texts_file "$P1_HELDOUT" \
    --calibration_texts_file "" --out_dir results/p1_preregister "${P1_PREREG_ARGS[@]}"
}

register_stage p1_preregister_run gpu "E12: run the 54 preregistered held-out cells (Table p1-preregister)" 1.2
stage_p1_preregister_run() {
  _p1_offline
  mkdir -p jobs logs/p1_preregister
  py - "$DEVICE" <<'PY'
import json, sys
device = sys.argv[1]
with open('results/p1_preregister/jobs.jsonl') as src, open('jobs/p1_preregister_run.jsonl', 'w') as dst:
    for line in src:
        if not line.strip():
            continue
        job = json.loads(line)
        safe = job['model_name'].replace('/', '_')
        if job['runner'] == 'p1_llama.py':
            out = f"{job['out_dir']}/{safe}_L{job['layer']}_N{job['uniform_N']}.json"
            tag = f"N{job['uniform_N']}"
        else:
            out = f"{job['out_dir']}/{safe}_L{job['layer']}_budget.json"
            tag = 'Nbudget'
        log = f"logs/p1_preregister/{safe}_L{job['layer']}_s{job['seed']}_{tag}.log"
        dst.write(json.dumps({'cmd': job['cmd'] + ['--device', device], 'log': log, 'out': out}) + '\n')
PY
  gpu_jobs jobs/p1_preregister_run.jsonl
}

register_stage p1_heldout_large_data cpu "Held-out eval: 320 WikiText test texts -> 64 calibration + 256 eval (~65k eval tokens)" 0
stage_p1_heldout_large_data() {
  py prepare_heldout_eval.py --hf-config wikitext-2-raw-v1 --hf-split test \
    --out "$P1_LARGE" --max-texts "$P1_LARGE_TEXTS" --min-chars 1200
  head -n "$P1_LARGE_CAL" "$P1_LARGE" > "$P1_LARGE_CAL_FILE"
  tail -n +"$((P1_LARGE_CAL + 1))" "$P1_LARGE" > "$P1_LARGE_EVAL_FILE"
  _p1_offline
  py - "$P1_LARGE_CAL_FILE" "$P1_LARGE_EVAL_FILE" "$P1_LLAMA" "$P1_PYTHIA" <<'PY'
import json, sys
from transformers import AutoTokenizer
cal, ev, models = sys.argv[1], sys.argv[2], sys.argv[3:]
load = lambda p: [json.loads(l)['text'] for l in open(p) if l.strip()]
texts = {'calibration': load(cal), 'eval': load(ev)}
stats = {'source': 'wikitext-2-raw-v1 test (shared with wikitext-103)', 'min_chars': 1200, 'max_T': 256,
         'n_texts': {k: len(v) for k, v in texts.items()}, 'tokens_at_max_T': {}}
for m in models:
    tok = AutoTokenizer.from_pretrained(m)
    stats['tokens_at_max_T'][m] = {k: int(sum(min(len(tok(t)['input_ids']), 256) for t in v))
                                   for k, v in texts.items()}
json.dump(stats, open('data/heldout/p1_large_stats.json', 'w'), indent=2, sort_keys=True)
print(json.dumps(stats, sort_keys=True))
PY
}

register_stage p1_heldout_large_run gpu "Held-out eval: Llama L0 curve (5 seeds) + Pythia L4/L8 budgets (3 seeds), two calibration variants" 6.0
stage_p1_heldout_large_run() {
  _p1_offline
  _p1_ensure_diag_cache
  local f variant cal S L sl sp root
  f=$(_p1_jobfile p1_heldout_large_run); sl=$(_p1_safe "$P1_LLAMA"); sp=$(_p1_safe "$P1_PYTHIA")
  mkdir -p logs/p1_heldout_large
  for variant in eval_only calib_eval; do
    if [[ $variant == eval_only ]]; then cal=""; else cal=$P1_LARGE_CAL_FILE; fi
    root=results/p1_heldout_large/$variant
    for S in "${P1_SEEDS[@]}"; do
      _p1_job "$f" "$root/llama_seed${S}/${sl}_L0_curve_seeds.json" "logs/p1_heldout_large/${variant}_llama_s${S}.log" \
        python -u p1_llama_seeds.py --model_name "$P1_LLAMA" --layer 0 --Ns "$P1_SEED_NS" \
        --seeds "$S" --max_T 256 --steps "$(_p1_steps 400)" --out_dir "$root/llama_seed${S}" \
        --calibration_texts_file "$cal" --eval_texts_file "$P1_LARGE_EVAL_FILE" --device "$DEVICE"
    done
    for L in "${P1_LARGE_PYTHIA_LAYERS[@]}"; do
      for S in "${P1_LARGE_PYTHIA_SEEDS[@]}"; do
        _p1_job "$f" "$root/pythia_seed${S}/${sp}_L${L}_budget.json" "logs/p1_heldout_large/${variant}_pythia_L${L}_s${S}.log" \
          python -u p1_budget_sweep.py --model_name "$P1_PYTHIA" --layer "$L" \
          --budgets "$P1_LARGE_PYTHIA_BUDGETS" --max_T 256 --steps "$(_p1_steps 500)" --lr 1e-3 \
          --seed "$S" --out_dir "$root/pythia_seed${S}" \
          --calibration_texts_file "$cal" --eval_texts_file "$P1_LARGE_EVAL_FILE" --device "$DEVICE"
      done
    done
  done
  gpu_jobs "$f"
}

register_stage p1_aggregate cpu "E12: figure p1-curves, p1_full.csv, seed and preregister tables" 0
stage_p1_aggregate() {
  py plot_p1.py
  py aggregate_p1_full.py
  py aggregate_p1_seeds.py
  py aggregate_p1_preregister.py
}

register_stage p1_heldout_large_aggregate cpu "Held-out eval: summary JSON + tables/p1_heldout_large.tex" 0
stage_p1_heldout_large_aggregate() { py aggregate_p1_heldout_large.py; }
