#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"
cd "${REPO_ROOT}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"

MODEL_TAG="${MODEL_TAG:-35B}"
USER_MODEL="${USER_MODEL:-Qwen3.5-35B-A3B}"
SEED="${SEED:-41}"
DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END-400}"
WORKERS="${WORKERS:-128}"
cap_positive_int "WORKERS" 128
MAX_TURNS="${MAX_TURNS:-60}"
SKILL_NAME="${SKILL_NAME:-xlsx}"
FINAL_SKILL_DIR="${FINAL_SKILL_DIR:?FINAL_SKILL_DIR is required}"
OUT_ROOT="${OUT_ROOT:-outputs_refine/skillcat_tte_${MODEL_TAG}}"
TTE_OUT_DIR="${TTE_OUT_DIR:-${OUT_ROOT}/tte_seed_pool/seed_${SEED}/tte}"
TOPOLOGY_SKILL_DIR="${TOPOLOGY_SKILL_DIR:-${TTE_OUT_DIR}/topology_skill/${SKILL_NAME}}"
RUN_BUILD_TOPOLOGY="${RUN_BUILD_TOPOLOGY:-1}"
RUN_TTE_EVAL="${RUN_TTE_EVAL:-1}"
MISSING_ONLY="${MISSING_ONLY:-0}"
TTE_TOP_K="${TTE_TOP_K:-7}"
TTE_MAX_CORE_BLOCKS="${TTE_MAX_CORE_BLOCKS:-16}"
TTE_ROUTER_MODE="${TTE_ROUTER_MODE:-llm_graph}"
TTE_ROUTER_MODEL="${TTE_ROUTER_MODEL:-${USER_MODEL}}"
TTE_ROUTER_GENERATION_CONFIG="${TTE_ROUTER_GENERATION_CONFIG:-${GENERATION_CONFIG}}"
TTE_ROUTER_CACHE_PATH="${TTE_ROUTER_CACHE_PATH:-${TTE_OUT_DIR}/router_cache/openai_client_cache.diskcache}"
TTE_ROUTER_SEMANTIC_GUARD="${TTE_ROUTER_SEMANTIC_GUARD:-0}"
TTE_EMBEDDING_PROVIDER="${TTE_EMBEDDING_PROVIDER:-local}"
TTE_EMBEDDING_MODEL_PATH="${TTE_EMBEDDING_MODEL_PATH:-the_path_of_xxx}"
TTE_EMBEDDING_DEVICE="${TTE_EMBEDDING_DEVICE:-cuda:0}"
TTE_EMBEDDING_BATCH_SIZE="${TTE_EMBEDDING_BATCH_SIZE:-16}"
TTE_EMBEDDING_BASE_URL="${TTE_EMBEDDING_BASE_URL:-http://127.0.0.1:8271/v1}"
TTE_EMBEDDING_API_KEY="${TTE_EMBEDDING_API_KEY:-EMPTY}"
TTE_EMBEDDING_MODEL="${TTE_EMBEDDING_MODEL:-Qwen3-Embedding-0.6B}"

LOG_DIR="${OUT_ROOT}/logs"
start_log "${LOG_DIR}" "run_tte"
install_trap "SkillCAT refined TTE"

require_positive_int "SEED" "${SEED}"
require_nonnegative_int "EVAL_START" "${EVAL_START}"
if [[ -n "${EVAL_END}" ]]; then
  require_positive_int "EVAL_END" "${EVAL_END}"
fi
require_positive_int "WORKERS" "${WORKERS}"
require_positive_int "MAX_TURNS" "${MAX_TURNS}"
require_positive_int "TTE_TOP_K" "${TTE_TOP_K}"
case "${TTE_ROUTER_MODE}" in
  llm_graph|embedding) ;;
  *) die "TTE_ROUTER_MODE must be llm_graph or embedding, got: ${TTE_ROUTER_MODE}" ;;
esac
case "${TTE_EMBEDDING_PROVIDER}" in
  local|openai) ;;
  *) die "TTE_EMBEDDING_PROVIDER must be local or openai, got: ${TTE_EMBEDDING_PROVIDER}" ;;
esac
require_positive_int "TTE_EMBEDDING_BATCH_SIZE" "${TTE_EMBEDDING_BATCH_SIZE}"
require_zero_or_one "TTE_ROUTER_SEMANTIC_GUARD" "${TTE_ROUTER_SEMANTIC_GUARD}"
require_zero_or_one "RUN_BUILD_TOPOLOGY" "${RUN_BUILD_TOPOLOGY}"
require_zero_or_one "RUN_TTE_EVAL" "${RUN_TTE_EVAL}"
require_zero_or_one "MISSING_ONLY" "${MISSING_ONLY}"
if [[ -n "${EVAL_END}" ]]; then
  [[ "${EVAL_END}" -gt "${EVAL_START}" ]] || die "EVAL_END must be greater than EVAL_START"
fi
require_file "${FINAL_SKILL_DIR}/SKILL.md"
require_path "${DATA_PATH}"
require_path "${GENERATION_CONFIG}"

stage_start "TTE: topology compile, graph routing, and task-level execution"
echo "source_skill=${FINAL_SKILL_DIR}"
echo "topology_skill=${TOPOLOGY_SKILL_DIR}"
echo "data=${DATA_PATH} [$(range_label "${EVAL_START}" "${EVAL_END}")]"
echo "user_model=${USER_MODEL}; seed=${SEED}; workers=${WORKERS}"
echo "router_mode=${TTE_ROUTER_MODE}; router_model=${TTE_ROUTER_MODEL}; route_top_k=${TTE_TOP_K}"
echo "embedding_provider=${TTE_EMBEDDING_PROVIDER}; embedding_model=${TTE_EMBEDDING_MODEL}"
echo "embedding_model_path=${TTE_EMBEDDING_MODEL_PATH}; embedding_device=${TTE_EMBEDDING_DEVICE}"
if [[ "${TTE_EMBEDDING_PROVIDER}" == "openai" ]]; then
  echo "embedding_base_url=${TTE_EMBEDDING_BASE_URL}"
fi
echo "router_semantic_guard=${TTE_ROUTER_SEMANTIC_GUARD}"
if [[ "${RUN_TTE_EVAL}" == "1" ]]; then
  check_llm_endpoint "TTE user model" "${USER_MODEL}"
fi
if [[ "${TTE_ROUTER_MODE}" == "llm_graph" && ( "${RUN_TTE_EVAL}" != "1" || "${TTE_ROUTER_MODEL}" != "${USER_MODEL}" ) ]]; then
  check_llm_endpoint "TTE router model" "${TTE_ROUTER_MODEL}"
fi

if [[ "${RUN_BUILD_TOPOLOGY}" == "1" ]]; then
  python scripts/tte/build_topology.py \
    --skill-dir "${FINAL_SKILL_DIR}" \
    --output-dir "${TOPOLOGY_SKILL_DIR}" \
    --skill-name "${SKILL_NAME}" \
    --topology-mode skill_dag \
    --max-core-blocks "${TTE_MAX_CORE_BLOCKS}"
else
  stage_skip "TTE topology build disabled"
fi

require_file "${TOPOLOGY_SKILL_DIR}/SKILL.md"
require_file "${TOPOLOGY_SKILL_DIR}/skill_ir.json"
require_file "${TOPOLOGY_SKILL_DIR}/skill_topology.json"

# TTE first builds the graph, retrieves graph nodes for each task with an LLM,
# and then executes tasks through a task-level worker pool.
tte_args=(
  --data-path "${DATA_PATH}"
  --topology-skill-dir "${TOPOLOGY_SKILL_DIR}"
  --skill-name "${SKILL_NAME}"
  --model "${USER_MODEL}"
  --seed "${SEED}"
  --start-idx "${EVAL_START}"
  --workers "${WORKERS}"
  --max-turns "${MAX_TURNS}"
  --generation-config "${GENERATION_CONFIG}"
  --run-dir "${TTE_OUT_DIR}/eval/topology_aware_execution"
  --top-k "${TTE_TOP_K}"
  --router-mode "${TTE_ROUTER_MODE}"
  --router-model "${TTE_ROUTER_MODEL}"
  --router-generation-config "${TTE_ROUTER_GENERATION_CONFIG}"
  --router-cache-path "${TTE_ROUTER_CACHE_PATH}"
  --embedding-provider "${TTE_EMBEDDING_PROVIDER}"
  --embedding-model-path "${TTE_EMBEDDING_MODEL_PATH}"
  --embedding-batch-size "${TTE_EMBEDDING_BATCH_SIZE}"
  --embedding-base-url "${TTE_EMBEDDING_BASE_URL}"
  --embedding-api-key "${TTE_EMBEDDING_API_KEY}"
  --embedding-model "${TTE_EMBEDDING_MODEL}"
)
if [[ -n "${TTE_EMBEDDING_DEVICE}" ]]; then
  tte_args+=(--embedding-device "${TTE_EMBEDDING_DEVICE}")
fi
if [[ -n "${EVAL_END}" ]]; then
  tte_args+=(--end-idx "${EVAL_END}")
fi
if [[ "${MISSING_ONLY}" == "1" ]]; then
  tte_args+=(--missing-only)
fi
if [[ "${TTE_ROUTER_SEMANTIC_GUARD}" == "1" ]]; then
  tte_args+=(--semantic-guard)
fi
if [[ "${RUN_TTE_EVAL}" != "1" ]]; then
  tte_args+=(--skip-inference)
fi
python scripts/tte/routed_eval.py "${tte_args[@]}"
if [[ "${RUN_TTE_EVAL}" == "1" ]]; then
  print_eval_summary \
    "TTE ${DATA_PATH} [$(range_label "${EVAL_START}" "${EVAL_END}")]" \
    "${TTE_OUT_DIR}/eval/topology_aware_execution/outputs/eval_official_results.json"
fi

stage_end "TTE: topology compile, graph routing, and task-level execution"
echo "TTE output: ${TTE_OUT_DIR}"
echo "TTE summary: ${TTE_OUT_DIR}/eval/tte_run_summary.json"
