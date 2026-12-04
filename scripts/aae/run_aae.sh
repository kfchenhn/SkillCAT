#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"
cd "${REPO_ROOT}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"

MODEL_TAG="${MODEL_TAG:-35B}"
MODEL="${MODEL:-Qwen3.5-35B-A3B}"
USER_MODEL="${USER_MODEL:-${MODEL}}"
SEED="${SEED:-41}"
SKILLCAT_MODE="${SKILLCAT_MODE:-deepening}"
START_SKILL_DIR="$(resolve_start_skill_dir "${SKILLCAT_MODE}" "${MODEL_TAG}" "${START_SKILL_DIR:-}")"
START_SKILL_NAME="$(require_allowed_skill_name "${START_SKILL_DIR}")"

DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_thinking_reasoning.json}"
EVAL_GENERATION_CONFIG="${EVAL_GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
CCE_STAGE_DIR="${CCE_STAGE_DIR:?CCE_STAGE_DIR is required}"
CCE_ERROR_JSON="${CCE_ERROR_JSON:-${CCE_STAGE_DIR}/cce/cce_error_records.json}"
CCE_SUCCESS_JSON="${CCE_SUCCESS_JSON:-${CCE_STAGE_DIR}/cce/cce_success_records.json}"
CCE_CANDIDATE_PATCHES_DIR="${CCE_CANDIDATE_PATCHES_DIR:-${CCE_STAGE_DIR}/evolved/cce/intermediates/map_patches}"
OUT_ROOT="${OUT_ROOT:-outputs_refine/skillcat_aae_${MODEL_TAG}}"
AAE_OUT_DIR="${AAE_OUT_DIR:-${OUT_ROOT}/aae_seed_pool/seed_${SEED}/aae}"

RUN_AAE_ASSESSMENT="${RUN_AAE_ASSESSMENT:-1}"
RUN_AAE_EVOLUTION="${RUN_AAE_EVOLUTION:-1}"
RUN_AAE_EVAL="${RUN_AAE_EVAL:-0}"
REUSE_ASSESSMENT="${REUSE_ASSESSMENT:-0}"
MISSING_ONLY="${MISSING_ONLY:-0}"
WORKERS="${WORKERS:-128}"
PATCH_WORKERS="${PATCH_WORKERS:-128}"
ASSESSMENT_WORKERS="${ASSESSMENT_WORKERS:-1}"
EVAL_WORKERS="${EVAL_WORKERS:-128}"
cap_positive_int "WORKERS" 128
cap_positive_int "PATCH_WORKERS" 128
cap_positive_int "ASSESSMENT_WORKERS" 128
cap_positive_int "EVAL_WORKERS" 128
MAX_TURNS="${MAX_TURNS:-60}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END:-400}"
AAE_ASSESSMENT_EVAL_BACKEND="${AAE_ASSESSMENT_EVAL_BACKEND:-subprocess}"
AAE_LLM_TIMEOUT_SECONDS="${AAE_LLM_TIMEOUT_SECONDS:-900}"
AAE_TIER_MERGE_BATCH_SIZE="${AAE_TIER_MERGE_BATCH_SIZE:-3}"

LOG_DIR="${OUT_ROOT}/logs"
start_log "${LOG_DIR}" "run_aae"
install_trap "SkillCAT refined AAE"

require_positive_int "SEED" "${SEED}"
require_positive_int "WORKERS" "${WORKERS}"
require_positive_int "PATCH_WORKERS" "${PATCH_WORKERS}"
require_positive_int "ASSESSMENT_WORKERS" "${ASSESSMENT_WORKERS}"
require_positive_int "EVAL_WORKERS" "${EVAL_WORKERS}"
require_positive_int "MAX_TURNS" "${MAX_TURNS}"
require_positive_int "AAE_LLM_TIMEOUT_SECONDS" "${AAE_LLM_TIMEOUT_SECONDS}"
require_positive_int "AAE_TIER_MERGE_BATCH_SIZE" "${AAE_TIER_MERGE_BATCH_SIZE}"
require_zero_or_one "RUN_AAE_ASSESSMENT" "${RUN_AAE_ASSESSMENT}"
require_zero_or_one "RUN_AAE_EVOLUTION" "${RUN_AAE_EVOLUTION}"
require_zero_or_one "RUN_AAE_EVAL" "${RUN_AAE_EVAL}"
require_zero_or_one "REUSE_ASSESSMENT" "${REUSE_ASSESSMENT}"
require_zero_or_one "MISSING_ONLY" "${MISSING_ONLY}"
if [[ -n "${CANDIDATE_LIMIT}" ]]; then
  require_positive_int "CANDIDATE_LIMIT" "${CANDIDATE_LIMIT}"
fi
require_file "${CCE_ERROR_JSON}"
require_file "${CCE_SUCCESS_JSON}"
[[ -d "${CCE_CANDIDATE_PATCHES_DIR}" ]] || die "candidate patches dir missing: ${CCE_CANDIDATE_PATCHES_DIR}"
require_path "${DATA_PATH}"
require_path "${GENERATION_CONFIG}"
require_path "${EVAL_GENERATION_CONFIG}"
stage_start "AAE: source-task assessment and score-tier merge"
echo "start_skill=${START_SKILL_DIR}"
echo "cce_error_records=${CCE_ERROR_JSON}"
echo "cce_success_records=${CCE_SUCCESS_JSON}"
echo "candidate_patches=${CCE_CANDIDATE_PATCHES_DIR}"
echo "out_dir=${AAE_OUT_DIR}"
echo "assessment=${RUN_AAE_ASSESSMENT}; evolution=${RUN_AAE_EVOLUTION}; heldout_eval=${RUN_AAE_EVAL}"
echo "merge_policy=source-task score -> ascending score-tier chunked merge"
echo "llm_timeout_seconds=${AAE_LLM_TIMEOUT_SECONDS}; tier_merge_batch_size=${AAE_TIER_MERGE_BATCH_SIZE}"
if [[ -n "${CANDIDATE_LIMIT}" ]]; then
  echo "candidate_limit=${CANDIDATE_LIMIT} (explicit)"
else
  echo "candidate_limit=all"
fi
check_llm_endpoint "AAE author model" "${MODEL}"
if [[ "${USER_MODEL}" != "${MODEL}" ]]; then
  check_llm_endpoint "AAE user model" "${USER_MODEL}"
fi

# AAE keeps candidate patches only when source-task replay demonstrates a real
# gain; low-scoring or harmful patches do not enter the final skill.
aae_args=(
  --error-json "${CCE_ERROR_JSON}"
  --success-json "${CCE_SUCCESS_JSON}"
  --start-skill-dir "${START_SKILL_DIR}"
  --output-dir "${AAE_OUT_DIR}"
  --data-path "${DATA_PATH}"
  --candidate-patches-dir "${CCE_CANDIDATE_PATCHES_DIR}"
  --model "${MODEL}"
  --user-model "${USER_MODEL}"
  --base-url "${OPENAI_BASE_URL}"
  --api-key "${OPENAI_API_KEY}"
  --cache-path "${AAE_OUT_DIR}/llm_cache/openai_client_cache.diskcache"
  --generation-config "${GENERATION_CONFIG}"
  --eval-generation-config "${EVAL_GENERATION_CONFIG}"
  --llm-timeout-seconds "${AAE_LLM_TIMEOUT_SECONDS}"
  --seed "${SEED}"
  --assessment-seed "${SEED}"
  --map-batch-size 1
  --max-workers "${WORKERS}"
  --assessment-workers "${ASSESSMENT_WORKERS}"
  --assessment-eval-backend "${AAE_ASSESSMENT_EVAL_BACKEND}"
  --patch-workers "${PATCH_WORKERS}"
  --max-verification-rounds 3
  --max-turns "${MAX_TURNS}"
  --records-per-patch 3
  --tier-merge-batch-size "${AAE_TIER_MERGE_BATCH_SIZE}"
)
if [[ "${RUN_AAE_ASSESSMENT}" == "0" ]]; then
  aae_args+=(--skip-assessment)
fi
if [[ "${RUN_AAE_EVOLUTION}" == "0" ]]; then
  aae_args+=(--skip-evolution)
fi
if [[ "${REUSE_ASSESSMENT}" == "1" ]]; then
  aae_args+=(--reuse-assessment)
fi
if [[ -n "${CANDIDATE_LIMIT}" ]]; then
  aae_args+=(--candidate-limit "${CANDIDATE_LIMIT}")
fi

# The refined AAE selects patches using source-task replay scores and valid
# patch application only; it does not inherit the historical text blacklist.
python scripts/aae/aae_evolve_refine.py "${aae_args[@]}"
require_file "${AAE_OUT_DIR}/aae_assessment_summary.json"
if [[ "${RUN_AAE_EVOLUTION}" == "1" ]]; then
  require_file "${AAE_OUT_DIR}/aae_evolution_summary.json"
fi

if [[ "${RUN_AAE_EVAL}" == "1" ]]; then
  eval_skill_dir="${AAE_OUT_DIR}/eval_skills/${START_SKILL_NAME}"
  require_file "${eval_skill_dir}/SKILL.md"
  run_preloaded_eval \
    "AAE held-out evaluation" \
    "${DATA_PATH}" \
    "${AAE_OUT_DIR}/eval_skills" \
    "${USER_MODEL}" \
    "${SEED}" \
    "${EVAL_START}" \
    "${EVAL_END}" \
    "${AAE_OUT_DIR}/eval" \
    "${MAX_TURNS}" \
    "${EVAL_WORKERS}" \
    "${EVAL_GENERATION_CONFIG}" \
    "${MISSING_ONLY}"
fi

python - "${AAE_OUT_DIR}" "${LOG_FILE}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

out_dir = Path(sys.argv[1])
assessment = json.loads((out_dir / "aae_assessment_summary.json").read_text(encoding="utf-8"))
evolution_file = out_dir / "aae_evolution_summary.json"
evolution = json.loads(evolution_file.read_text(encoding="utf-8")) if evolution_file.is_file() else {}
payload = {
    "status": "completed",
    "completed_at": datetime.now().isoformat(timespec="seconds"),
    "stage": "AAE",
    "semantics": "candidate patches -> source-task replay scoring -> score-tier merge -> final skill",
    "selected_patch_count": assessment.get("selected_patch_count"),
    "status_counts": assessment.get("status_counts"),
    "merge_policy_version": assessment.get("merge_policy_version"),
    "evolved_skill_dir": evolution.get("evolved_skill_dir"),
    "eval_skills_root": evolution.get("eval_skills_root"),
    "assessment_summary": str(out_dir / "aae_assessment_summary.json"),
    "evolution_summary": str(evolution_file),
    "log_file": sys.argv[2],
}
(out_dir / "aae_stage_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
print(
    "[Result summary] AAE: "
    f"selected_patches={assessment.get('selected_patch_count')}, "
    f"status_counts={assessment.get('status_counts')}, "
    f"merge_policy={assessment.get('merge_policy_version')}"
)
PY

stage_end "AAE: source-task assessment and score-tier merge"
