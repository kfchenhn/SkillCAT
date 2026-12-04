#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/common.sh"
cd "${REPO_ROOT}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"

MODEL_TAG="${MODEL_TAG:-35B}"
AUTHOR_MODEL="${AUTHOR_MODEL:-${MODEL:-Qwen3.5-35B-A3B}}"
USER_MODEL="${USER_MODEL:-${AUTHOR_MODEL}}"
SEED="${SEED:-41}"
SKILLCAT_MODE="${SKILLCAT_MODE:-deepening}"
START_SKILL_DIR="$(resolve_start_skill_dir "${SKILLCAT_MODE}" "${MODEL_TAG}" "${START_SKILL_DIR:-}")"
START_SKILL_NAME="$(require_allowed_skill_name "${START_SKILL_DIR}")"

DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
TRAIN_START="${TRAIN_START:-0}"
TRAIN_END="${TRAIN_END:-200}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END:-400}"
SAMPLE_SEEDS="${SAMPLE_SEEDS:-41,42,43,44,45}"
WORKERS="${WORKERS:-128}"
cap_positive_int "WORKERS" 128
# Keep WORKERS as the public concurrency control. Stage-specific variables can
# lower concurrency independently when a stage would otherwise overload.
CCE_WORKERS="${CCE_WORKERS:-${WORKERS}}"
AAE_WORKERS="${AAE_WORKERS:-${WORKERS}}"
AAE_PATCH_WORKERS="${AAE_PATCH_WORKERS:-${WORKERS}}"
# AAE assessment controls replay concurrency within each patch. Default to one
# so it does not multiply PATCH_WORKERS into an excessive process count.
AAE_ASSESSMENT_WORKERS="${AAE_ASSESSMENT_WORKERS:-1}"
TTE_WORKERS="${TTE_WORKERS:-${WORKERS}}"
cap_positive_int "CCE_WORKERS" 128
cap_positive_int "AAE_WORKERS" 128
cap_positive_int "AAE_PATCH_WORKERS" 128
cap_positive_int "AAE_ASSESSMENT_WORKERS" 128
cap_positive_int "TTE_WORKERS" 128
MAX_TURNS="${MAX_TURNS:-60}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
THINK_GENERATION_CONFIG="${THINK_GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_thinking_reasoning.json}"

RUN_CCE="${RUN_CCE:-1}"
RUN_AAE="${RUN_AAE:-1}"
RUN_TTE="${RUN_TTE:-1}"
RUN_PRE_CCE_EVAL="${RUN_PRE_CCE_EVAL:-1}"
RUN_POST_CCE_EVAL="${RUN_POST_CCE_EVAL:-${RUN_CCE_EVAL:-1}}"
RUN_POST_AAE_EVAL="${RUN_POST_AAE_EVAL:-${RUN_AAE_EVAL:-1}}"
RUN_POST_TTE_EVAL="${RUN_POST_TTE_EVAL:-${RUN_TTE_EVAL:-1}}"
MISSING_ONLY="${MISSING_ONLY:-0}"

OUT_ROOT="${OUT_ROOT:-outputs_refine/skillcat_${MODEL_TAG}_${SKILLCAT_MODE}}"
CCE_OUT_ROOT="${CCE_OUT_ROOT:-${OUT_ROOT}/cce}"
AAE_OUT_ROOT="${AAE_OUT_ROOT:-${OUT_ROOT}/aae}"
TTE_OUT_ROOT="${TTE_OUT_ROOT:-${OUT_ROOT}/tte}"
FULL_SUMMARY_FILE="${FULL_SUMMARY_FILE:-${OUT_ROOT}/skillcat_pipeline_summary.json}"

LOG_DIR="${OUT_ROOT}/logs"
start_log "${LOG_DIR}" "run_skillcat"
install_trap "SkillCAT refined full pipeline"

for name in RUN_CCE RUN_AAE RUN_TTE RUN_PRE_CCE_EVAL RUN_POST_CCE_EVAL RUN_POST_AAE_EVAL RUN_POST_TTE_EVAL MISSING_ONLY; do
  require_zero_or_one "${name}" "${!name}"
done
require_positive_int "SEED" "${SEED}"
require_positive_int "WORKERS" "${WORKERS}"
require_positive_int "CCE_WORKERS" "${CCE_WORKERS}"
require_positive_int "AAE_WORKERS" "${AAE_WORKERS}"
require_positive_int "AAE_PATCH_WORKERS" "${AAE_PATCH_WORKERS}"
require_positive_int "AAE_ASSESSMENT_WORKERS" "${AAE_ASSESSMENT_WORKERS}"
require_positive_int "TTE_WORKERS" "${TTE_WORKERS}"
require_path "${DATA_PATH}"
require_path "${GENERATION_CONFIG}"
require_path "${THINK_GENERATION_CONFIG}"

cce_stage_dir="${CCE_OUT_ROOT}/cce_seed_pool/seed_${SEED}"
aae_out_dir="${AAE_OUT_ROOT}/aae_seed_pool/seed_${SEED}/aae"
tte_out_dir="${TTE_OUT_ROOT}/tte_seed_pool/seed_${SEED}/tte"
stable_generation_config="${GENERATION_CONFIG}"
checkpoint_eval_root="${OUT_ROOT}/checkpoint_eval"

stage_start "SkillCAT refined full pipeline"
echo "CCE: multi-seed trajectories -> contrastive causal evidence plus all-success/all-failure fallback -> candidate patches"
echo "AAE: source-task replay scoring -> score-tier merge -> final skill"
echo "TTE: topology compile -> per-task LLM graph retrieval -> compact skill context -> eval"
echo "mode=${SKILLCAT_MODE}; start_skill=${START_SKILL_DIR}; skill_name=${START_SKILL_NAME}"
echo "author=${AUTHOR_MODEL}; user=${USER_MODEL}; seed=${SEED}; sample_seeds=${SAMPLE_SEEDS}"
echo "data=${DATA_PATH}; train=$(range_label "${TRAIN_START}" "${TRAIN_END}"); eval=$(range_label "${EVAL_START}" "${EVAL_END}")"
echo "out_root=${OUT_ROOT}"
echo "eval_checkpoints=pre_cce:${RUN_PRE_CCE_EVAL}, post_cce:${RUN_POST_CCE_EVAL}, post_aae:${RUN_POST_AAE_EVAL}, post_tte:${RUN_POST_TTE_EVAL}"
if [[ -n "${AAE_CANDIDATE_LIMIT:-}" ]]; then
  echo "aae_candidate_limit=${AAE_CANDIDATE_LIMIT} (explicit)"
else
  echo "aae_candidate_limit=all"
fi

check_llm_endpoint "SkillCAT author model" "${AUTHOR_MODEL}"
if [[ "${USER_MODEL}" != "${AUTHOR_MODEL}" ]]; then
  check_llm_endpoint "SkillCAT user model" "${USER_MODEL}"
fi

if [[ "${RUN_PRE_CCE_EVAL}" == "1" ]]; then
  pre_cce_eval_dir="${checkpoint_eval_root}/pre_cce"
  pre_cce_skills_root="${pre_cce_eval_dir}/skills"
  prepare_isolated_skills_root "${START_SKILL_DIR}" "${pre_cce_skills_root}" "${START_SKILL_NAME}"
  run_preloaded_eval \
    "pre-CCE start-skill evaluation" \
    "${DATA_PATH}" \
    "${pre_cce_skills_root}" \
    "${USER_MODEL}" \
    "${SEED}" \
    "${EVAL_START}" \
    "${EVAL_END}" \
    "${pre_cce_eval_dir}/eval" \
    "${MAX_TURNS}" \
    "${WORKERS}" \
    "${stable_generation_config}" \
    "${MISSING_ONLY}"
else
  stage_skip "pre-CCE evaluation disabled"
fi

if [[ "${RUN_CCE}" == "1" ]]; then
  (
    export MODEL_TAG MODEL="${AUTHOR_MODEL}" SEED SAMPLE_SEEDS SKILLCAT_MODE START_SKILL_DIR
    export DATA_PATH TRAIN_START TRAIN_END EVAL_START EVAL_END
    export WORKERS="${CCE_WORKERS}" MAX_TURNS GENERATION_CONFIG THINK_GENERATION_CONFIG
    export OUT_ROOT="${CCE_OUT_ROOT}"
    export RUN_CCE_EVAL="${RUN_POST_CCE_EVAL}" MISSING_ONLY
    export RUN_CCE_PIPELINE="${RUN_CCE_PIPELINE:-1}"
    export RUN_CCE_MAP="${RUN_CCE_MAP:-1}"
    bash scripts/cce/run_cce.sh
  )
else
  stage_skip "CCE disabled; reusing ${cce_stage_dir}"
fi

if [[ "${RUN_AAE}" == "1" ]]; then
  (
    export MODEL_TAG MODEL="${AUTHOR_MODEL}" USER_MODEL SEED SKILLCAT_MODE START_SKILL_DIR
    export DATA_PATH EVAL_START EVAL_END
    export GENERATION_CONFIG="${THINK_GENERATION_CONFIG}"
    export EVAL_GENERATION_CONFIG="${stable_generation_config}"
    export CCE_STAGE_DIR="${cce_stage_dir}"
    export OUT_ROOT="${AAE_OUT_ROOT}"
    export AAE_OUT_DIR="${aae_out_dir}"
    export RUN_AAE_ASSESSMENT="${RUN_AAE_ASSESSMENT:-1}"
    export RUN_AAE_EVOLUTION="${RUN_AAE_EVOLUTION:-1}"
    export RUN_AAE_EVAL="${RUN_POST_AAE_EVAL}"
    export WORKERS="${AAE_WORKERS}"
    export PATCH_WORKERS="${AAE_PATCH_WORKERS}"
    export ASSESSMENT_WORKERS="${AAE_ASSESSMENT_WORKERS}"
    export EVAL_WORKERS="${AAE_WORKERS}"
    export MAX_TURNS
    export CANDIDATE_LIMIT="${AAE_CANDIDATE_LIMIT:-}"
    export MISSING_ONLY
    bash scripts/aae/run_aae.sh
  )
else
  stage_skip "AAE disabled; reusing ${aae_out_dir}"
fi

final_skill_dir="${FINAL_SKILL_DIR:-${aae_out_dir}/eval_skills/${START_SKILL_NAME}}"
if [[ ! -f "${final_skill_dir}/SKILL.md" ]]; then
  final_skill_dir="${aae_out_dir}/evolved/${START_SKILL_NAME}"
fi
require_file "${final_skill_dir}/SKILL.md"

if [[ "${RUN_TTE}" == "1" ]]; then
  (
    export MODEL_TAG USER_MODEL SEED DATA_PATH EVAL_START EVAL_END
    export GENERATION_CONFIG
    export FINAL_SKILL_DIR="${final_skill_dir}"
    export SKILL_NAME="${START_SKILL_NAME}"
    export OUT_ROOT="${TTE_OUT_ROOT}"
    export TTE_OUT_DIR="${tte_out_dir}"
    export WORKERS="${TTE_WORKERS}"
    export MAX_TURNS
    export RUN_TTE_EVAL="${RUN_POST_TTE_EVAL}" MISSING_ONLY
    export RUN_BUILD_TOPOLOGY="${RUN_BUILD_TOPOLOGY:-1}"
    export TTE_TOP_K="${TTE_TOP_K:-7}"
    export TTE_ROUTER_MODE="${TTE_ROUTER_MODE:-llm_graph}"
    export TTE_ROUTER_MODEL="${USER_MODEL}"
    export TTE_ROUTER_GENERATION_CONFIG="${GENERATION_CONFIG}"
    bash scripts/tte/run_tte.sh
  )
else
  stage_skip "TTE disabled"
fi

python - \
  "${FULL_SUMMARY_FILE}" \
  "${LOG_FILE}" \
  "${SKILLCAT_MODE}" \
  "${START_SKILL_DIR}" \
  "${START_SKILL_NAME}" \
  "${AUTHOR_MODEL}" \
  "${USER_MODEL}" \
  "${SEED}" \
  "${cce_stage_dir}" \
  "${aae_out_dir}" \
  "${tte_out_dir}" \
  "${final_skill_dir}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

(
    summary_file,
    log_file,
    mode,
    start_skill,
    skill_name,
    author_model,
    user_model,
    seed,
    cce_stage,
    aae_out,
    tte_out,
    final_skill,
) = sys.argv[1:]
out_root = Path(summary_file).parent
payload = {
    "status": "completed",
    "completed_at": datetime.now().isoformat(timespec="seconds"),
    "system": "SkillCAT",
    "design": {
        "CCE": "multi-seed same-task trajectories -> contrastive causal evidence plus all-success/all-failure fallback -> candidate skill patches",
        "AAE": "candidate patches -> source-task replay assessment -> score-tier merge -> final skill",
        "TTE": "final skill -> topology compilation -> per-task LLM graph retrieval -> compact skill context -> execution and evaluation",
    },
    "mode": mode,
    "seed": seed,
    "skill_name": skill_name,
    "start_skill_dir": start_skill,
    "author_model": author_model,
    "user_model": user_model,
    "cce_stage_dir": cce_stage,
    "cce_summary": str(Path(cce_stage) / "cce_stage_summary.json"),
    "aae_out_dir": aae_out,
    "aae_summary": str(Path(aae_out) / "aae_stage_summary.json"),
    "final_skill_dir": final_skill,
    "checkpoint_evals": {
        "pre_cce": str(out_root / "checkpoint_eval" / "pre_cce" / "eval" / "outputs" / "eval_official_results.json"),
        "post_cce": str(Path(cce_stage) / "eval" / "outputs" / "eval_official_results.json"),
        "post_aae": str(Path(aae_out) / "eval" / "outputs" / "eval_official_results.json"),
        "post_tte": str(Path(tte_out) / "eval" / "topology_aware_execution" / "outputs" / "eval_official_results.json"),
    },
    "tte_out_dir": tte_out,
    "tte_summary": str(Path(tte_out) / "eval" / "tte_run_summary.json"),
    "log_file": log_file,
}
path = Path(summary_file)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY

stage_end "SkillCAT refined full pipeline"
