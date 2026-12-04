#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"
cd "${REPO_ROOT}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"

MODEL_TAG="${MODEL_TAG:-35B}"
MODEL="${MODEL:-Qwen3.5-35B-A3B}"
SEED="${SEED:-41}"
SAMPLE_SEEDS="${SAMPLE_SEEDS:-41,42,43,44,45}"
SKILLCAT_MODE="${SKILLCAT_MODE:-deepening}"
START_SKILL_DIR="$(resolve_start_skill_dir "${SKILLCAT_MODE}" "${MODEL_TAG}" "${START_SKILL_DIR:-}")"
START_SKILL_NAME="$(require_allowed_skill_name "${START_SKILL_DIR}")"

DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
TRAIN_START="${TRAIN_START:-0}"
TRAIN_END="${TRAIN_END:-200}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END:-400}"
WORKERS="${WORKERS:-128}"
cap_positive_int "WORKERS" 128
MAX_TURNS="${MAX_TURNS:-60}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
THINK_GENERATION_CONFIG="${THINK_GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_thinking_reasoning.json}"
CCE_APPLY_GENERATION_CONFIG="${CCE_APPLY_GENERATION_CONFIG:-${THINK_GENERATION_CONFIG}}"
CCE_APPLY_WORKERS="${CCE_APPLY_WORKERS:-4}"
CCE_APPLY_MERGE_BATCH_SIZE="${CCE_APPLY_MERGE_BATCH_SIZE:-5}"
CCE_APPLY_MAX_MERGE_LEVELS="${CCE_APPLY_MAX_MERGE_LEVELS:-5}"
CCE_APPLY_LLM_TIMEOUT_SECONDS="${CCE_APPLY_LLM_TIMEOUT_SECONDS:-900}"
CCE_APPLY_REQUEST_RETRIES="${CCE_APPLY_REQUEST_RETRIES:-1}"
OUT_ROOT="${OUT_ROOT:-outputs_refine/skillcat_cce_${MODEL_TAG}}"

RUN_CCE_PIPELINE="${RUN_CCE_PIPELINE:-1}"
RUN_CCE_MAP="${RUN_CCE_MAP:-1}"
RUN_CCE_EVAL="${RUN_CCE_EVAL:-0}"
MISSING_ONLY="${MISSING_ONLY:-0}"
SKILLCAT_VERBOSE="${SKILLCAT_VERBOSE:-0}"

LOG_DIR="${OUT_ROOT}/logs"
start_log "${LOG_DIR}" "run_cce"
install_trap "SkillCAT refined CCE"

require_positive_int "SEED" "${SEED}"
require_positive_int "WORKERS" "${WORKERS}"
require_positive_int "CCE_APPLY_WORKERS" "${CCE_APPLY_WORKERS}"
require_positive_int "CCE_APPLY_MERGE_BATCH_SIZE" "${CCE_APPLY_MERGE_BATCH_SIZE}"
require_positive_int "CCE_APPLY_MAX_MERGE_LEVELS" "${CCE_APPLY_MAX_MERGE_LEVELS}"
require_positive_int "CCE_APPLY_LLM_TIMEOUT_SECONDS" "${CCE_APPLY_LLM_TIMEOUT_SECONDS}"
[[ "${CCE_APPLY_REQUEST_RETRIES}" =~ ^[0-9]+$ ]] || die "CCE_APPLY_REQUEST_RETRIES must be a non-negative integer, got: ${CCE_APPLY_REQUEST_RETRIES}"
require_positive_int "MAX_TURNS" "${MAX_TURNS}"
require_zero_or_one "RUN_CCE_PIPELINE" "${RUN_CCE_PIPELINE}"
require_zero_or_one "RUN_CCE_MAP" "${RUN_CCE_MAP}"
require_zero_or_one "RUN_CCE_EVAL" "${RUN_CCE_EVAL}"
require_zero_or_one "MISSING_ONLY" "${MISSING_ONLY}"
require_zero_or_one "SKILLCAT_VERBOSE" "${SKILLCAT_VERBOSE}"
require_path "${DATA_PATH}"
require_path "${GENERATION_CONFIG}"
require_path "${THINK_GENERATION_CONFIG}"
require_path "${CCE_APPLY_GENERATION_CONFIG}"

normalize_csv_to_array "${SAMPLE_SEEDS}" sample_seed_list
[[ "${#sample_seed_list[@]}" -ge 2 ]] || die "SAMPLE_SEEDS must contain at least two seeds for CCE"

stage_dir="${OUT_ROOT}/cce_seed_pool/seed_${SEED}"
trajectory_dir="${stage_dir}/trajectory"
cce_dir="${stage_dir}/cce"
evolve_dir="${stage_dir}/evolved/cce"
initial_skills_root="${stage_dir}/initial_skills"
initial_skill_dir="${initial_skills_root}/${START_SKILL_NAME}"
cce_error_json="${cce_dir}/cce_error_records.json"
cce_success_json="${cce_dir}/cce_success_records.json"
map_patches_dir="${evolve_dir}/intermediates/map_patches"
cce_skill_dir="${evolve_dir}/${START_SKILL_NAME}"
eval_skills_root="${evolve_dir}/eval_skills"
cce_apply_intermediates="${evolve_dir}/intermediates/cce_only_apply"

stage_start "CCE: multi-seed contrastive extraction"
echo "mode=${SKILLCAT_MODE}; start_skill=${START_SKILL_DIR}; skill_name=${START_SKILL_NAME}"
echo "author_model=${MODEL}; seed=${SEED}; sample_seeds=${SAMPLE_SEEDS}"
echo "train=${DATA_PATH} [$(range_label "${TRAIN_START}" "${TRAIN_END}")]"
echo "out_root=${OUT_ROOT}"
echo "fallback=all-success/all-failure single-trajectory evidence"
check_llm_endpoint "CCE author model" "${MODEL}"

mkdir -p "${trajectory_dir}" "${cce_dir}" "${evolve_dir}"

if [[ "${RUN_CCE_PIPELINE}" == "1" ]]; then
  if [[ "${MISSING_ONLY}" != "1" ]]; then
    rm -rf "${trajectory_dir}" "${cce_dir}"
    mkdir -p "${trajectory_dir}" "${cce_dir}" "${evolve_dir}"
  fi
  prepare_isolated_skills_root "${START_SKILL_DIR}" "${initial_skills_root}" "${START_SKILL_NAME}"

  # Prefer success/failure pairs across seeds for the same task. All-success
  # and all-failure tasks fall back to single-trajectory evidence.
  cce_seed_total="${#sample_seed_list[@]}"
  cce_seed_done=0
  for sample_seed in "${sample_seed_list[@]}"; do
    cce_seed_done=$((cce_seed_done + 1))
    print_batch_progress "CCE seed sampling sample_seed=${sample_seed}" "${cce_seed_done}" "${cce_seed_total}"
    mkdir -p "${trajectory_dir}/outputs/seed_${sample_seed}" "${trajectory_dir}/logs/seed_${sample_seed}" "${trajectory_dir}/work/seed_${sample_seed}"
    missing_args=()
    if [[ "${MISSING_ONLY}" == "1" ]]; then
      # Do not rely on results.json alone: failed samples can have execution
      # records but no *_output.xlsx, so let the runner retry missing workbooks.
      missing_args=(--missing_only)
    fi
    stage_start "CCE sampling seed=${sample_seed}"
    python run_spreadsheetbench.py \
      --data_path "${DATA_PATH}" \
      --model "${MODEL}" \
      --agent cli_skill_preloaded \
      --skills_dir "${initial_skills_root}" \
      --log_dir "${trajectory_dir}/logs/seed_${sample_seed}" \
      --log_format markdown \
      --working_dir "${trajectory_dir}/work/seed_${sample_seed}" \
      --output_dir "${trajectory_dir}/outputs/seed_${sample_seed}" \
      --results_file "${trajectory_dir}/outputs/seed_${sample_seed}/results.json" \
      --max_turns "${MAX_TURNS}" \
      --workers "${WORKERS}" \
      --seeds "${sample_seed}" \
      --generation_config "${GENERATION_CONFIG}" \
      --start_idx "${TRAIN_START}" \
      --end_idx "${TRAIN_END}" \
      "${missing_args[@]}"
    stage_end "CCE sampling seed=${sample_seed}"
    run_output_postprocess \
      "CCE sampling seed=${sample_seed}: output postprocess" \
      "${DATA_PATH}" \
      "${trajectory_dir}/outputs/seed_${sample_seed}" \
      "${TRAIN_START}" \
      "${TRAIN_END}" \
      "${WORKERS}" \
      "light"
    cleanup_libreoffice_for_paths \
      "CCE sampling seed=${sample_seed}: final cleanup" \
      "${trajectory_dir}/work/seed_${sample_seed}" \
      "${trajectory_dir}/outputs/seed_${sample_seed}"
  done

  python evaluate_with_official.py \
    --data_path "${DATA_PATH}" \
    --output_dir "${trajectory_dir}/outputs" \
    --repeat "${#sample_seed_list[@]}" \
    --start_idx "${TRAIN_START}" \
    --end_idx "${TRAIN_END}" \
    --verbose

  python analyze_results.py \
    --eval_results "${trajectory_dir}/outputs" \
    --base_log_dir "${trajectory_dir}/logs" \
    --repeat "${#sample_seed_list[@]}" \
    --csv "${cce_dir}/trajectory_eval_log_index.csv" \
    --no_details

  cce_args=(
    --eval_dir "${trajectory_dir}/outputs"
    --logs_dir "${trajectory_dir}/logs"
    --data_path "${DATA_PATH}"
    --work_dir "${trajectory_dir}/work"
    --output "${cce_error_json}"
    --success_output "${cce_success_json}"
    --model "${MODEL}"
    --workers "${WORKERS}"
    --request_retries 3
    --max_log_chars 24000
    --pair_strategy "${CCE_PAIR_STRATEGY:-random}"
    --include_fallback
    --fallback_selection "${CCE_FALLBACK_SELECTION:-random}"
    --agentic_error_dir "${cce_dir}/agentic_error_analysis"
    --agentic_error_max_turns "${CCE_AGENTIC_ERROR_MAX_TURNS:-20}"
    --agentic_error_workers "${CCE_AGENTIC_ERROR_WORKERS:-8}"
    --generation_config "${THINK_GENERATION_CONFIG}"
    --parse_failure_dir "${cce_dir}/parse_failures"
  )
  python scripts/cce/extract.py "${cce_args[@]}"
else
  stage_skip "CCE trajectory sampling and extraction disabled"
fi

require_file "${cce_error_json}"
require_file "${cce_success_json}"

if [[ "${RUN_CCE_MAP}" == "1" ]]; then
  stage_start "CCE: candidate patch MAP generation"
  prepare_isolated_skills_root "${START_SKILL_DIR}" "${evolve_dir}" "${START_SKILL_NAME}"
  map_verbose_args=()
  if [[ "${SKILLCAT_VERBOSE}" == "1" ]]; then
    map_verbose_args=(--verbose)
  fi
  python scripts/cce/map_patches.py \
    --error-json "${cce_error_json}" \
    --success-json "${cce_success_json}" \
    --skill-dir "${cce_skill_dir}" \
    --model "${MODEL}" \
    --batch-size 1 \
    --max-workers "${WORKERS}" \
    --generation-config "${THINK_GENERATION_CONFIG}" \
    --seed "${SEED}" \
    --patch-pipeline json \
    --intermediates-dir "${evolve_dir}/intermediates" \
    --parse-failure-dir "${evolve_dir}/parse_failures" \
    "${map_verbose_args[@]}"
  stage_end "CCE: candidate patch MAP generation"
else
  stage_skip "CCE MAP generation disabled"
fi

[[ -d "${map_patches_dir}" ]] || die "CCE candidate patches missing: ${map_patches_dir}"

if [[ "${RUN_CCE_EVAL}" == "1" ]]; then
  stage_start "CCE: merge/apply MAP patches for post-CCE evaluation"
  echo "cce_apply: config=${CCE_APPLY_GENERATION_CONFIG}, workers=${CCE_APPLY_WORKERS}, merge_batch=${CCE_APPLY_MERGE_BATCH_SIZE}, max_merge_levels=${CCE_APPLY_MAX_MERGE_LEVELS}, timeout=${CCE_APPLY_LLM_TIMEOUT_SECONDS}s, retries=${CCE_APPLY_REQUEST_RETRIES}"
  prepare_isolated_skills_root "${cce_skill_dir}" "${eval_skills_root}" "${START_SKILL_NAME}"
  python scripts/cce/apply_map_patches.py \
    --start-skill-dir "${START_SKILL_DIR}" \
    --candidate-patches-dir "${map_patches_dir}" \
    --output-dir "${eval_skills_root}/${START_SKILL_NAME}" \
    --intermediates-dir "${cce_apply_intermediates}" \
    --model "${MODEL}" \
    --base-url "${OPENAI_BASE_URL}" \
    --api-key "${OPENAI_API_KEY}" \
    --generation-config "${CCE_APPLY_GENERATION_CONFIG}" \
    --cache-path "${evolve_dir}/llm_cache/openai_client_cache.diskcache" \
    --seed "${SEED}" \
    --max-workers "${CCE_APPLY_WORKERS}" \
    --merge-batch-size "${CCE_APPLY_MERGE_BATCH_SIZE}" \
    --max-merge-levels "${CCE_APPLY_MAX_MERGE_LEVELS}" \
    --llm-timeout-seconds "${CCE_APPLY_LLM_TIMEOUT_SECONDS}" \
    --request-retries "${CCE_APPLY_REQUEST_RETRIES}" \
    --parse-failure-dir "${evolve_dir}/parse_failures_cce_apply"
  stage_end "CCE: merge/apply MAP patches for post-CCE evaluation"
  run_preloaded_eval \
    "post-CCE CCE-only held-out evaluation" \
    "${DATA_PATH}" \
    "${eval_skills_root}" \
    "${MODEL}" \
    "${SEED}" \
    "${EVAL_START}" \
    "${EVAL_END}" \
    "${stage_dir}/eval" \
    "${MAX_TURNS}" \
    "${WORKERS}" \
    "${GENERATION_CONFIG}" \
    "${MISSING_ONLY}"
fi

python - "${stage_dir}" "${cce_error_json}" "${cce_success_json}" "${map_patches_dir}" "${LOG_FILE}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

stage_dir = Path(sys.argv[1])
error_json = Path(sys.argv[2])
success_json = Path(sys.argv[3])
patch_dir = Path(sys.argv[4])
payload = {
    "status": "completed",
    "completed_at": datetime.now().isoformat(timespec="seconds"),
    "stage": "CCE",
    "semantics": "multi-seed same-task trajectories -> contrastive causal evidence plus all-success/all-failure fallback -> candidate skill patches",
    "error_records": str(error_json),
    "success_records": str(success_json),
    "candidate_patches_dir": str(patch_dir),
    "candidate_patch_count": len(list(patch_dir.glob("*.json"))) if patch_dir.is_dir() else 0,
    "log_file": sys.argv[5],
}
(stage_dir / "cce_stage_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
print(
    "[Result summary] CCE: "
    f"error_records={len(json.loads(error_json.read_text(encoding='utf-8')))}, "
    f"success_fallback_records={len(json.loads(success_json.read_text(encoding='utf-8')))}, "
    f"candidate_patches={payload['candidate_patch_count']}"
)
PY

stage_end "CCE: multi-seed contrastive extraction"
