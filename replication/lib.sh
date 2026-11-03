
STAGE_NAMES=()
STAGE_KINDS=()
STAGE_DESCS=()
STAGE_GPUH=()

register_stage() {
  STAGE_NAMES+=("$1")
  STAGE_KINDS+=("$2")
  STAGE_DESCS+=("$3")
  STAGE_GPUH+=("$4")
}

log_info() { echo "[$(date +%H:%M:%S)] $*"; }

PYBIN="${PYBIN:-}"

py() {
  if [[ -n "$PYBIN" ]]; then
    "$PYBIN" "$@"
  else
    uv run --project "$SRC_ROOT" --locked --extra models python "$@"
  fi
}

gpu_jobs() {
  local jobs="$1" per_gpu="${2:-1}"
  [[ -s "$jobs" ]] || { log_info "gpu_jobs: no jobs in $jobs"; return 0; }
  local resolved="${jobs%.jsonl}.resolved.jsonl"
  "$PYBIN" - "$jobs" "$resolved" "$PYBIN" <<'PY'
import json, os, sys
src, dst, pybin = sys.argv[1:4]
with open(src) as f, open(dst, "w") as out:
    for line in f:
        if not line.strip():
            continue
        job = json.loads(line)
        if job["cmd"] and job["cmd"][0] in ("python", "python3"):
            job["cmd"][0] = pybin
        for key in ("log", "out"):
            d = os.path.dirname(job.get(key, ""))
            if d:
                os.makedirs(d, exist_ok=True)
        out.write(json.dumps(job) + "\n")
PY
  local t=$(( THREADS / per_gpu > 0 ? THREADS / per_gpu : 1 ))
  OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
    "$PYBIN" -u orchestrate.py --gpus $GPU_LIST --jobs "$resolved" --max-concurrent-per-gpu "$per_gpu"
  "$PYBIN" - "$resolved" <<'PY'
import json, os, sys
missing = []
for line in open(sys.argv[1]):
    if line.strip():
        job = json.loads(line)
        if not os.path.exists(job["out"]):
            missing.append((job["out"], job["log"]))
if missing:
    print(f"gpu_jobs: {len(missing)} job(s) produced no output:", file=sys.stderr)
    for out, log in missing[:20]:
        print(f"  {out}  (log: {log})", file=sys.stderr)
    sys.exit(1)
PY
}

need_file() {
  local f
  for f in "$@"; do
    [[ -e "$f" ]] || { echo "missing required input: $f" >&2; return 1; }
  done
}
