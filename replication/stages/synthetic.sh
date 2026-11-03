
_syn_jobs() {
  local exp=$1 flag=""
  [[ "${SMOKE:-0}" == 1 ]] && flag="--smoke"
  py synthetic_jobs.py "$exp" $flag --out "jobs/syn_${exp}.jsonl"
  gpu_jobs "jobs/syn_${exp}.jsonl" "${SYN_JOBS_PER_GPU:-1}"
}

_syn_agg() {
  if [[ "${SMOKE:-0}" == 1 ]]; then
    py "$@" || log_info "smoke: '$*' could not run on the toy grid (expected; needs full results)"
  else
    py "$@"
  fi
}

register_stage syn_sanity gpu "Value-selective scan sanity tests (App. E.4 Tests 1-3)" 0.2
stage_syn_sanity() {
  [[ -f results/mamba_sanity.json ]] && { log_info "results/mamba_sanity.json exists, skipping"; return 0; }
  local gpu="${GPU_LIST%% *}"
  if [[ "${SMOKE:-0}" == 1 ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" MAMBA_SANITY_STEPS=20 py mamba_sanity.py
  else
    CUDA_VISIBLE_DEVICES="$gpu" py mamba_sanity.py
  fi
}

register_stage syn_e1 gpu "E1 bound tightness: 5 families x 7 N x 4 seeds (+5th smooth seed), 146 runs" 12
stage_syn_e1() { _syn_jobs e1; }

register_stage syn_e2 gpu "E2 per-channel K*d_v scaling: 4 d_v x 7 N x 4 seeds, 112 runs" 2.5
stage_syn_e2() { _syn_jobs e2; }

register_stage syn_e2_shared gpu "E2 shared-state K*d_v scaling: 4 d_v x 6 N x 3 seeds, 72 runs" 8.5
stage_syn_e2_shared() { _syn_jobs e2_shared; }

register_stage syn_e2_dv8_retry gpu "E2 d_v=8 shared-state convergence retry, 12 runs (App. E.9)" 1
stage_syn_e2_dv8_retry() { _syn_jobs e2_dv8_retry; }

register_stage syn_e2_dv16 gpu "E2 d_v=16 shared-state extension, 36 runs (App. E.9)" 1
stage_syn_e2_dv16() { _syn_jobs e2_dv16; }

register_stage syn_e5 gpu "E5 smooth-to-retrieval interpolation: 9 alpha x 4 N x 3 seeds, 108 runs" 3
stage_syn_e5() { _syn_jobs e5; }

register_stage syn_e6 gpu "E6 cliff optimization at N=K=64: 6 configs x 5 seeds, 30 runs" 4
stage_syn_e6() { _syn_jobs e6; }

register_stage syn_e7 gpu "E7 scale check (T=1024, K=128 and clean K=128): 30 runs" 3
stage_syn_e7() { _syn_jobs e7; }

register_stage syn_sai_e6 gpu "SAI warm start on the retrieval_clean cliff, 4 runs (App. C)" 0.1
stage_syn_sai_e6() { _syn_jobs sai_e6; }

register_stage syn_opnorm gpu "Operator-norm estimator check, 30 vs 200 power steps, 36 runs (App. F)" 2
stage_syn_opnorm() { _syn_jobs opnorm; }

register_stage syn_e9_value_selective gpu "E9 value-selective recurrences on synthetic targets, 80 runs" 4
stage_syn_e9_value_selective() { _syn_jobs e9_value_selective; }

register_stage syn_e10_adversarial gpu "E10 adversarial value-dependent targets, 135 attempts + lr=1e-3 retry of missing" 8
stage_syn_e10_adversarial() {
  _syn_jobs e10_adversarial
  [[ "${SMOKE:-0}" == 1 ]] || _syn_jobs e10_retry
}

register_stage syn_e15_coherence gpu "E4/E15 coherence sweep: 4 families x 3 R x 3 K x 2 N x 5 seeds + alpha grid, 390 runs" 15
stage_syn_e15_coherence() { _syn_jobs e15_coherence; }

register_stage syn_agg_tables_figures cpu "Synthetic CSVs, tables and figures (E1/E2/E5-E7/E9/E10/E15)" 0
stage_syn_agg_tables_figures() {
  mkdir -p figures tables ../../paper/tables ../../paper/figures
  _syn_agg plots.py
  _syn_agg plots_extended.py
  _syn_agg spectra_figure.py
  _syn_agg aggregate_e11.py
  _syn_agg plot_e11_adversarial.py
  _syn_agg aggregate_e15.py
  _syn_agg aggregate_dv8_retry.py
  _syn_agg aggregate_mamba_lm.py
  _syn_agg -c "import generate_value_selective_tables as g; g.make_value_selective_table('../../paper/tables/value_selective_sweep.tex')"
}

register_stage syn_agg_audits cpu "Coherence, common-memory bound, baselines, op-norm, d_v=16 and SAI summaries" 0
stage_syn_agg_audits() {
  _syn_agg coherence_extended.py
  _syn_agg coherence_min_vs_median.py
  _syn_agg common_memory_bound.py
  _syn_agg audit_diagnostic_baselines.py
  _syn_agg aggregate_synthetic_audits.py
  _syn_agg aggregate_sai_warm_start.py
}
