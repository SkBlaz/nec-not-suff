#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$ROOT"
PAPER_SRC="${PAPER_DIR:-$ROOT/../paper}"
HAVE_PAPER=0; [[ -f "$PAPER_SRC/main.tex" ]] && HAVE_PAPER=1

usage() {
  cat <<'EOF'
Usage: ./replicate.sh [options]
  (no options)      full run on all idle GPUs
  --smoke           toy-sized run of every stage (CPU ok)
  --list            list stages with GPU-hour estimates
  --only a,b        run only these stages
  --from NAME       run NAME and every later stage
  --force NAME      rerun NAME even if it is marked done
  --gpus "0 1"      GPUs to use
  --run-id ID       output folder runs/ID (default: full or smoke)
  --setup-only      install uv and the pinned environment, then exit
EOF
}

SMOKE=0; RUN_ID=""; GPU_LIST="${GPUS:-}"; ONLY=""; FROM=""; FORCE=""; LIST=0; SETUP_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --run-id) RUN_ID="$2"; shift ;;
    --gpus) GPU_LIST="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --from) FROM="$2"; shift ;;
    --force) FORCE="$2"; shift ;;
    --list) LIST=1 ;;
    --setup-only) SETUP_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
[[ -n "$RUN_ID" ]] || { [[ $SMOKE == 1 ]] && RUN_ID=smoke || RUN_ID=full; }
DEVICE=cpu; N_GPUS=1; RUN_DIR=""; EXP=""; HF_HOME="${HF_HOME:-}"

source "$SRC_ROOT/replication/lib.sh"
for f in synthetic lm p1; do
  source "$SRC_ROOT/replication/stages/$f.sh"
done

register_stage final_cross_aggregate cpu "Diagnostic-rule summary (needs E3, E8, E15 and E12 outputs)" 0
stage_final_cross_aggregate() {
  py aggregate_diagnostic_rules.py
}

register_stage final_paper cpu "Copy regenerated tables/figures into the run's paper/ and build main.pdf" 0
stage_final_paper() {
  local used f
  if [[ $HAVE_PAPER == 0 ]]; then
    cp -p tables/* "$RUN_DIR/paper/tables/" 2> /dev/null || true
    cp -p figures/* "$RUN_DIR/paper/figures/" 2> /dev/null || true
    log_info "final_paper: no paper sources at $PAPER_SRC; collected tables/figures, skipped the PDF"
    return 0
  fi
  used=$(grep -oE '\\(input|includegraphics(\[[^]]*\])?)\{(tables|figures)/[^}]*\}' "$RUN_DIR/paper/main.tex" \
         | sed -E 's/.*\{((tables|figures)\/[^}]*)\}/\1/' | sort -u)
  for f in $used; do
    [[ "$f" == tables/* && "$f" != *.tex ]] && f="$f.tex"
    [[ -f "$RUN_DIR/paper/$f" ]] || continue
    used+=$'\n'$(grep -oE '\\input\{tables/[^}]*\}' "$RUN_DIR/paper/$f" | sed -E 's/.*\{([^}]*)\}/\1/' || true)
  done
  used=$(echo "$used" | sed '/^$/d' | sort -u)
  : > "$RUN_DIR/paper/REGENERATED.txt"
  for f in $used; do
    [[ "$f" == tables/* && "$f" != *.tex ]] && f="$f.tex"
    if [[ -f "$f" ]]; then cp "$f" "$RUN_DIR/paper/$f"; fi
    if [[ -f "$f" || "$RUN_DIR/paper/$f" -nt "$RUN_DIR/status/.started" ]]; then
      echo "$f" >> "$RUN_DIR/paper/REGENERATED.txt"
    fi
  done
  ( cd "$RUN_DIR/paper"
    if command -v latexmk > /dev/null; then latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null
    elif command -v tectonic > /dev/null; then tectonic main.tex > /dev/null 2>&1
    else log_info "no latexmk/tectonic: skipping PDF build"; fi )
}

register_stage final_compare cpu "Compare this run's paper tables with the paper's (COMPARISON.md)" 0
stage_final_compare() {
  if [[ $HAVE_PAPER == 0 ]]; then
    log_info "final_compare: no paper sources at $PAPER_SRC; nothing to compare against"
    return 0
  fi
  py "$SRC_ROOT/replication/compare_results.py" \
    --stored "$PAPER_SRC/tables" --replicated "$RUN_DIR/paper/tables" \
    --regenerated-list "$RUN_DIR/paper/REGENERATED.txt" --out "$RUN_DIR/COMPARISON.md"
}

RUN_DIR="$ROOT/runs/$RUN_ID"
PIDFILE="$RUN_DIR/replicate.pid"
LOGFILE="$RUN_DIR/replicate.log"

running_pid() {
  local pid
  [[ -s "$PIDFILE" ]] || return 1
  pid=$(cat "$PIDFILE")
  kill -0 "$pid" 2> /dev/null && echo "$pid"
}

if [[ $LIST == 1 ]]; then
  printf "%-32s %-4s %8s  %s\n" STAGE KIND GPU-H DESCRIPTION
  total=0
  for i in "${!STAGE_NAMES[@]}"; do
    printf "%-32s %-4s %8s  %s\n" "${STAGE_NAMES[$i]}" "${STAGE_KINDS[$i]}" "${STAGE_GPUH[$i]}" "${STAGE_DESCS[$i]}"
    total=$(awk -v a="$total" -v b="${STAGE_GPUH[$i]}" 'BEGIN{print a+b}')
  done
  echo "estimated total: $total GPU-hours (one L4); divide by the number of GPUs for wall time"
  exit 0
fi

if [[ $SETUP_ONLY == 0 ]]; then
  mkdir -p "$RUN_DIR"
  if pid=$(running_pid) && [[ "$pid" != $$ ]]; then
    echo "Replication '$RUN_ID' is already running (pid $pid); not starting a second copy." >&2
    exit 1
  fi
  echo $$ > "$PIDFILE"
  trap 'rm -f "$PIDFILE"' EXIT
  exec > >(tee -a "$LOGFILE") 2>&1
fi

if ! command -v uv > /dev/null; then
  log_info "installing uv (https://docs.astral.sh/uv/)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
log_info "syncing the pinned environment (uv.lock, extra: models)"
uv sync --project "$SRC_ROOT" --locked --extra models
PYBIN="$(uv run --project "$SRC_ROOT" --locked --extra models python -c 'import sys; print(sys.executable)')"
export PYBIN
[[ $SETUP_ONLY == 1 ]] && { log_info "environment ready: $PYBIN"; exit 0; }

if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
  DEVICE=cuda
  if [[ -z "$GPU_LIST" ]]; then
    busy=""
    while IFS=', ' read -r idx used; do
      if (( used < 2048 )); then GPU_LIST+="$idx "; else busy+="$idx ($used MiB) "; fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    [[ -z "$busy" ]] || log_info "skipping GPUs already in use: $busy(set GPUS=\"...\" to override)"
    [[ -n "$GPU_LIST" ]] || { echo "Every GPU is in use; free one or set GPUS." >&2; exit 1; }
  fi
else
  DEVICE=cpu; GPU_LIST="0"
  NO_GPU=1
fi
GPU_LIST="$(echo $GPU_LIST)"
N_GPUS=$(echo "$GPU_LIST" | wc -w | tr -d ' ')

NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
THREADS=${THREADS:-$(( NCPU / N_GPUS > 8 ? 8 : (NCPU / N_GPUS > 0 ? NCPU / N_GPUS : 1) ))}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
       VECLIB_MAXIMUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS

SYN_JOBS_PER_GPU=${SYN_JOBS_PER_GPU:-$([[ $DEVICE == cuda ]] && echo 4 || echo 1)}

EXP="$RUN_DIR/source/experiments"
export SMOKE DEVICE GPU_LIST N_GPUS RUN_DIR EXP SRC_ROOT SYN_JOBS_PER_GPU HAVE_PAPER PAPER_SRC
export HF_HOME="${HF_HOME:-$RUN_DIR/hf_cache}"
mkdir -p "$RUN_DIR/status" "$RUN_DIR/logs/stages" "$EXP" "$RUN_DIR/paper/tables" "$RUN_DIR/paper/figures"
[[ -e "$RUN_DIR/status/.started" ]] || touch "$RUN_DIR/status/.started"

rsync -a --delete \
  --exclude results/ --exclude logs/ --exclude data/ --exclude tables/ --exclude figures/ \
  --exclude __pycache__/ --exclude '*.jsonl' \
  "$SRC_ROOT/experiments/" "$EXP/"
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/data" "$EXP/tables" "$EXP/figures"
if [[ $HAVE_PAPER == 1 ]]; then
  if [[ ! -e "$RUN_DIR/paper/main.tex" ]]; then
    cp -Rp "$PAPER_SRC/tables" "$PAPER_SRC/figures" "$RUN_DIR/paper/"
  fi
  cp "$PAPER_SRC/main.tex" "$PAPER_SRC/references.bib" "$PAPER_SRC/neurips_2026.sty" "$RUN_DIR/paper/"
fi
ln -sfn source/experiments/results "$RUN_DIR/results"

{
  echo "run_id: $RUN_ID"; echo "smoke: $SMOKE"; echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -a)"; echo "device: $DEVICE"; echo "gpus: $GPU_LIST"
  echo "uv: $(uv --version)"; echo "python: $("$PYBIN" --version 2>&1)"
  "$PYBIN" -c 'import torch; print("torch:", torch.__version__, "cuda:", torch.version.cuda)' 2>/dev/null || true
  command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
  echo; echo "packages:"; uv pip freeze --python "$PYBIN" 2>/dev/null || true
} > "$RUN_DIR/ENVIRONMENT.txt"

cat > "$RUN_DIR/README.md" <<EOF
# Replication run \`$RUN_ID\`

Produced by \`replicate.sh\`$( [[ $SMOKE == 1 ]] && echo " in **smoke mode** (toy settings; numbers are not meaningful)" ).

| Path | Contents |
| --- | --- |
| \`results/\` | raw per-run records (symlink to \`source/experiments/results/\`) |
| \`source/experiments/\` | the code that produced them, plus \`logs/\`, \`data/\`, \`tables/\`, \`figures/\` |
| \`paper/\` | this run's tables and figures; with the paper sources also \`main.tex\`, \`main.pdf\`, \`REGENERATED.txt\` |
| \`COMPARISON.md\` | this run's paper tables compared with the paper's (only with the paper sources) |
| \`logs/stages/\` | one log per stage |
| \`status/\` | completion markers; rerun the same command to resume |
| \`ENVIRONMENT.txt\` | host, GPUs, driver, Python and package versions |
EOF

selected=()
started_from=0
for i in "${!STAGE_NAMES[@]}"; do
  name="${STAGE_NAMES[$i]}"
  if [[ -n "$ONLY" ]]; then
    [[ ",$ONLY," == *",$name,"* ]] && selected+=("$i")
  elif [[ -n "$FROM" ]]; then
    [[ "$name" == "$FROM" ]] && started_from=1
    [[ $started_from == 1 ]] && selected+=("$i")
  else
    selected+=("$i")
  fi
done
[[ ${#selected[@]} -gt 0 ]] || { echo "no stages selected (see --list)" >&2; exit 2; }
if [[ "${NO_GPU:-0}" == 1 && $SMOKE == 0 ]]; then
  for i in "${selected[@]}"; do
    if [[ "${STAGE_KINDS[$i]}" == gpu ]]; then
      echo "No NVIDIA GPU found and stage ${STAGE_NAMES[$i]} needs one. Use --smoke for a CPU" \
           "pipeline check, or --only with CPU stages to re-aggregate a finished run." >&2
      exit 1
    fi
  done
fi

log_info "run dir: $RUN_DIR  (smoke=$SMOKE, device=$DEVICE, gpus=$GPU_LIST, synthetic jobs per GPU=$SYN_JOBS_PER_GPU)"
run_t0=$(date +%s)
failed=""; blocked=""
for i in "${selected[@]}"; do
  name="${STAGE_NAMES[$i]}"
  group="${name%%_*}"
  marker="$RUN_DIR/status/$name.done"
  if [[ -e "$marker" && ",$FORCE," != *",$name,"* ]]; then
    log_info "skip  $name (done)"
    continue
  fi
  if [[ " $blocked " == *" $group "* || ( "$group" == final && -n "$failed" ) ]]; then
    log_info "skip  $name (an earlier stage it may depend on failed)"
    continue
  fi
  log_info "start $name: ${STAGE_DESCS[$i]}"
  t0=$(date +%s)
  for attempt in 1 2; do
    set +e
    ( set -euo pipefail; cd "$EXP"; [[ $attempt == 1 ]] || SYN_JOBS_PER_GPU=1; "stage_$name" ) \
      >> "$RUN_DIR/logs/stages/$name.log" 2>&1
    rc=$?
    set -e
    [[ $rc != 0 && $attempt == 1 ]] || break
    log_info "retry $name (exit $rc; see $RUN_DIR/logs/stages/$name.log)"
    sleep 60
  done
  if [[ $rc == 0 ]]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $(( $(date +%s) - t0 ))s" > "$marker"
    log_info "done  $name ($(( $(date +%s) - t0 ))s)"
  else
    log_info "FAILED $name; see $RUN_DIR/logs/stages/$name.log"
    tail -n 20 "$RUN_DIR/logs/stages/$name.log" >&2
    failed+="$name "; blocked+="$group "
  fi
done
elapsed=$(( $(date +%s) - run_t0 ))
if [[ -n "$failed" ]]; then
  log_info "finished with failures after $(( elapsed / 3600 ))h$(( elapsed % 3600 / 60 ))m. Failed: $failed"
  log_info "fix the cause, then run the same command again to resume"
  exit 1
fi
log_info "finished in $(( elapsed / 3600 ))h$(( elapsed % 3600 / 60 ))m. Results: $RUN_DIR (see README.md and COMPARISON.md)"
