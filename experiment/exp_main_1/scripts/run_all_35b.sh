#!/usr/bin/env bash
set -euo pipefail

# Refined Main Experiment 1.
# Purpose: run the SkillCAT design directly:
#   CCE -> AAE -> TTE
#
# This entry keeps the original main-experiment defaults but removes baseline,
# Trace2Skill reference reuse, broad cache discovery, and legacy ablation
# fallbacks from the main path.

OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL OPENAI_API_KEY

AUTHOR_MODEL_TAG="${AUTHOR_MODEL_TAG:-35B}"
MODEL_TAG="${MODEL_TAG:-35B}"
AUTHOR_MODEL="${AUTHOR_MODEL:-Qwen3.5-35B-A3B}"
USER_SPECS="${USER_SPECS:-35B:Qwen3.5-35B-A3B}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${EXP_DIR}/../scripts/common.sh"
REPO_ROOT="$(skillcat_refine_repo_root "${EXP_DIR}")"

if [[ "$(skillcat_refine_spec_count "${USER_SPECS}")" -gt 1 ]]; then
  normalized="${USER_SPECS//，/,}"
  IFS=',' read -r -a specs <<< "${normalized}"
  for spec in "${specs[@]}"; do
    spec="$(skillcat_refine_trim "${spec}")"
    [[ -z "${spec}" ]] && continue
    child_results="$(skillcat_refine_default_result_dir "${EXP_DIR}" "${AUTHOR_MODEL}" "${spec}")"
    echo "== Split USER_SPECS=${spec}; results=${child_results}"
    env USER_SPECS="${spec}" RESULTS_DIR="${child_results}" bash "${BASH_SOURCE[0]}"
  done
  exit 0
fi

PRIMARY_USER_TAG="$(skillcat_refine_first_spec_tag "${USER_SPECS}")"
PRIMARY_USER_MODEL="$(skillcat_refine_first_spec_model "${USER_SPECS}")"
USER_MODEL="${USER_MODEL:-${PRIMARY_USER_MODEL}}"
RESULTS_DIR="${RESULTS_DIR:-$(skillcat_refine_default_result_dir "${EXP_DIR}" "${AUTHOR_MODEL}" "${USER_SPECS}")}"

skillcat_refine_start_log "${RESULTS_DIR}/logs" "run_all_refine"
cd "${REPO_ROOT}"

SEED="${SEED:-41}"
SAMPLE_SEEDS="${SAMPLE_SEEDS:-41,42,43,44,45}"
DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
FULL_DATA_PATH="${FULL_DATA_PATH:-data/all_data_912_v0.1}"
OOD_DATA_PATH="${OOD_DATA_PATH:-data/WikiTableQuestionsSelection_spreadsheet}"
TRAIN_START="${TRAIN_START:-0}"
TRAIN_END="${TRAIN_END:-200}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END:-400}"
FULL_EVAL_START="${FULL_EVAL_START:-0}"
FULL_EVAL_END="${FULL_EVAL_END-}"
OOD_EVAL_START="${OOD_EVAL_START:-0}"
OOD_EVAL_END="${OOD_EVAL_END-}"

WORKERS="${WORKERS:-128}"
OOD_WORKERS="${OOD_WORKERS:-128}"
MAX_TURNS="${MAX_TURNS:-60}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
THINK_GENERATION_CONFIG="${THINK_GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_thinking_reasoning.json}"

RUN_SKILLCAT_DEEPENING="${RUN_SKILLCAT_DEEPENING:-1}"
RUN_SKILLCAT_CREATION="${RUN_SKILLCAT_CREATION:-1}"
RUN_CCE="${RUN_CCE:-1}"
RUN_AAE="${RUN_AAE:-1}"
RUN_TTE="${RUN_TTE:-1}"
RUN_PRE_CCE_EVAL="${RUN_PRE_CCE_EVAL:-1}"
RUN_POST_CCE_EVAL="${RUN_POST_CCE_EVAL:-${RUN_CCE_EVAL:-1}}"
RUN_POST_AAE_EVAL="${RUN_POST_AAE_EVAL:-${RUN_AAE_EVAL:-1}}"
RUN_POST_TTE_EVAL="${RUN_POST_TTE_EVAL:-${RUN_TTE_EVAL:-1}}"
# The public release bundles only the 400-instance verified split. Full
# SpreadsheetBench (912 tasks) and WikiTQ OOD data are external, so these two
# stages are off by default. Override to 1 after preparing FULL_DATA_PATH /
# OOD_DATA_PATH as described in the README.
RUN_FULL_DATA="${RUN_FULL_DATA:-0}"
RUN_OOD="${RUN_OOD:-0}"
MISSING_ONLY="${MISSING_ONLY:-0}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  TRAIN_END="5"
  EVAL_START="200"
  EVAL_END="205"
  FULL_EVAL_END="10"
  OOD_EVAL_END="5"
  SAMPLE_SEEDS="41,42"
  WORKERS="2"
  OOD_WORKERS="2"
fi

require_path() {
  local path="$1"
  if [[ ! -e "${path}" ]]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
}

validate_optional_range() {
  local label="$1"
  local start="$2"
  local end="$3"
  [[ "${start}" =~ ^[0-9]+$ ]] || {
    echo "${label}_START must be a non-negative integer, got: ${start}" >&2
    exit 1
  }
  if [[ -n "${end}" ]]; then
    [[ "${end}" =~ ^[0-9]+$ && "${end}" -gt "${start}" ]] || {
      echo "${label}_END must be empty or greater than ${label}_START, got: ${start}:${end}" >&2
      exit 1
    }
  fi
}

validate_flag() {
  local name="$1"
  local value="${!name:-}"
  [[ "${value}" == "0" || "${value}" == "1" ]] || {
    echo "${name} must be 0 or 1, got: ${value}" >&2
    exit 1
  }
}

cap_positive_int() {
  local name="$1"
  local cap="$2"
  local value="${!name:-}"
  [[ "${value}" =~ ^[0-9]+$ && "${value}" -ge 1 ]] || {
    echo "${name} must be a positive integer, got: ${value}" >&2
    exit 1
  }
  local numeric=$((10#${value}))
  if [[ "${numeric}" -gt "${cap}" ]]; then
    echo "warning: ${name}=${numeric} is capped to ${cap} for stable spreadsheet execution" >&2
    printf -v "${name}" '%s' "${cap}"
  else
    printf -v "${name}" '%s' "${numeric}"
  fi
}

run_skillcat_mode() {
  local mode="$1"
  local start_skill="$2"
  local skill_name="${start_skill##*/}"
  local out_root="${RESULTS_DIR}/skillcat_${mode}"
  local aae_out="${out_root}/aae/aae_seed_pool/seed_${SEED}/aae"
  local final_skill
  local heldout_topology_skill_dir="${out_root}/tte/tte_seed_pool/seed_${SEED}/tte/topology_skill/${skill_name}"
  local full_tte_root="${out_root}/full_data_tte"
  local ood_tte_root="${out_root}/ood_tte"

  echo
  echo "== SkillCAT ${mode}: CCE -> AAE -> TTE held-out =="
  echo "out_root=${out_root}"
  (
    export MODEL_TAG="${AUTHOR_MODEL_TAG}"
    export AUTHOR_MODEL USER_MODEL SEED SAMPLE_SEEDS SKILLCAT_MODE="${mode}" START_SKILL_DIR="${start_skill}"
    export DATA_PATH TRAIN_START TRAIN_END EVAL_START EVAL_END
    export WORKERS
    export MAX_TURNS GENERATION_CONFIG THINK_GENERATION_CONFIG
    export RUN_CCE RUN_AAE RUN_TTE
    export RUN_PRE_CCE_EVAL RUN_POST_CCE_EVAL RUN_POST_AAE_EVAL RUN_POST_TTE_EVAL MISSING_ONLY
    export AAE_CANDIDATE_LIMIT="${AAE_CANDIDATE_LIMIT:-}"
    export OUT_ROOT="${out_root}"
    export FULL_SUMMARY_FILE="${out_root}/skillcat_pipeline_summary.json"
    bash scripts/run_skillcat.sh
  )
  skillcat_refine_print_eval_summary \
    "SkillCAT ${mode} held-out TTE" \
    "${out_root}/tte/tte_seed_pool/seed_${SEED}/tte/eval/topology_aware_execution/outputs/eval_official_results.json"

  final_skill="$(skillcat_refine_final_skill_dir "${aae_out}" "${skill_name}")"
  require_path "${heldout_topology_skill_dir}/skill_topology.json"

  if [[ "${RUN_FULL_DATA}" == "1" ]]; then
    echo
    echo "== SkillCAT ${mode}: full data TTE =="
    (
      export MODEL_TAG="${AUTHOR_MODEL_TAG}"
      export USER_MODEL SEED DATA_PATH="${FULL_DATA_PATH}" EVAL_START="${FULL_EVAL_START}" EVAL_END="${FULL_EVAL_END}"
      export WORKERS MAX_TURNS GENERATION_CONFIG MISSING_ONLY
      export FINAL_SKILL_DIR="${final_skill}"
      export SKILL_NAME="${skill_name}"
      export OUT_ROOT="${full_tte_root}"
      export TOPOLOGY_SKILL_DIR="${heldout_topology_skill_dir}"
      export RUN_BUILD_TOPOLOGY=0
      export RUN_TTE_EVAL=1
      export TTE_TOP_K="${TTE_TOP_K:-7}"
      export TTE_ROUTER_MODE="${TTE_ROUTER_MODE:-llm_graph}"
      export TTE_ROUTER_MODEL="${USER_MODEL}"
      export TTE_ROUTER_GENERATION_CONFIG="${GENERATION_CONFIG}"
      bash scripts/tte/run_tte.sh
    )
    skillcat_refine_print_eval_summary \
      "SkillCAT ${mode} full data TTE" \
      "${full_tte_root}/tte_seed_pool/seed_${SEED}/tte/eval/topology_aware_execution/outputs/eval_official_results.json"
  else
    echo "== Skipping full data TTE for ${mode} =="
  fi

  if [[ "${RUN_OOD}" == "1" ]]; then
    echo
    echo "== SkillCAT ${mode}: OOD TTE =="
    (
      export MODEL_TAG="${AUTHOR_MODEL_TAG}"
      export USER_MODEL SEED DATA_PATH="${OOD_DATA_PATH}" EVAL_START="${OOD_EVAL_START}" EVAL_END="${OOD_EVAL_END}"
      export WORKERS="${OOD_WORKERS}" MAX_TURNS GENERATION_CONFIG MISSING_ONLY
      export FINAL_SKILL_DIR="${final_skill}"
      export SKILL_NAME="${skill_name}"
      export OUT_ROOT="${ood_tte_root}"
      export TOPOLOGY_SKILL_DIR="${heldout_topology_skill_dir}"
      export RUN_BUILD_TOPOLOGY=0
      export RUN_TTE_EVAL=1
      export TTE_TOP_K="${TTE_TOP_K:-7}"
      export TTE_ROUTER_MODE="${TTE_ROUTER_MODE:-llm_graph}"
      export TTE_ROUTER_MODEL="${USER_MODEL}"
      export TTE_ROUTER_GENERATION_CONFIG="${GENERATION_CONFIG}"
      bash scripts/tte/run_tte.sh
    )
    skillcat_refine_print_eval_summary \
      "SkillCAT ${mode} OOD TTE" \
      "${ood_tte_root}/tte_seed_pool/seed_${SEED}/tte/eval/topology_aware_execution/outputs/eval_official_results.json"
  else
    echo "== Skipping OOD TTE for ${mode} =="
  fi
}

cap_positive_int "WORKERS" 128
cap_positive_int "OOD_WORKERS" 128
for flag in RUN_SKILLCAT_DEEPENING RUN_SKILLCAT_CREATION RUN_CCE RUN_AAE RUN_TTE RUN_PRE_CCE_EVAL RUN_POST_CCE_EVAL RUN_POST_AAE_EVAL RUN_POST_TTE_EVAL RUN_FULL_DATA RUN_OOD MISSING_ONLY; do
  validate_flag "${flag}"
done
require_path "${DATA_PATH}"
if [[ "${RUN_FULL_DATA}" == "1" ]]; then
  require_path "${FULL_DATA_PATH}"
fi
if [[ "${RUN_OOD}" == "1" ]]; then
  require_path "${OOD_DATA_PATH}"
fi
require_path "${GENERATION_CONFIG}"
require_path "${THINK_GENERATION_CONFIG}"
require_path "spreadsheet_agent/skills/xlsx/SKILL.md"
require_path "spreadsheet_agent/skills/xlsx-35B/SKILL.md"
validate_optional_range "FULL_EVAL" "${FULL_EVAL_START}" "${FULL_EVAL_END}"
validate_optional_range "OOD_EVAL" "${OOD_EVAL_START}" "${OOD_EVAL_END}"

echo "== Refined Main Experiment 1 =="
echo "results=${RESULTS_DIR}"
echo "log=${LOG_FILE}"
echo "author=${AUTHOR_MODEL}; user=${PRIMARY_USER_TAG}:${USER_MODEL}"
echo "seed=${SEED}; sample_seeds=${SAMPLE_SEEDS}"
echo "train=${DATA_PATH} [${TRAIN_START}:${TRAIN_END}]"
echo "eval=${DATA_PATH} [${EVAL_START}:${EVAL_END}]"
echo "full=${FULL_DATA_PATH} [${FULL_EVAL_START}:${FULL_EVAL_END:-all}]"
echo "ood=${OOD_DATA_PATH} [${OOD_EVAL_START}:${OOD_EVAL_END:-all}]"
echo "stages=CCE->AAE->TTE"
echo "stage_switches=cce:${RUN_CCE}, aae:${RUN_AAE}, tte:${RUN_TTE}"
echo "heldout_eval_checkpoints=pre_cce:${RUN_PRE_CCE_EVAL}, post_cce:${RUN_POST_CCE_EVAL}, post_aae:${RUN_POST_AAE_EVAL}, post_tte:${RUN_POST_TTE_EVAL}"

if [[ "${RUN_SKILLCAT_DEEPENING}" == "1" ]]; then
  run_skillcat_mode "deepening" "spreadsheet_agent/skills/xlsx"
fi

if [[ "${RUN_SKILLCAT_CREATION}" == "1" ]]; then
  run_skillcat_mode "creation" "spreadsheet_agent/skills/xlsx-35B"
fi

python - "${RESULTS_DIR}" "${LOG_FILE}" "${SEED}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1])
seed = sys.argv[3]

def tte_metric(root_dir: Path) -> str:
    return str(
        root_dir
        / "tte_seed_pool"
        / f"seed_{seed}"
        / "tte"
        / "eval"
        / "topology_aware_execution"
        / "outputs"
        / "eval_official_results.json"
    )

mode_results = {}
for mode in ("deepening", "creation"):
    mode_dir = root / f"skillcat_{mode}"
    if not mode_dir.is_dir():
        continue
    mode_results[mode] = {
        "heldout": {
            "pipeline_summary": str(mode_dir / "skillcat_pipeline_summary.json"),
            "pre_cce_results_file": str(mode_dir / "checkpoint_eval" / "pre_cce" / "eval" / "outputs" / "eval_official_results.json"),
            "post_cce_results_file": str(mode_dir / "cce" / "cce_seed_pool" / f"seed_{seed}" / "eval" / "outputs" / "eval_official_results.json"),
            "post_aae_results_file": str(mode_dir / "aae" / "aae_seed_pool" / f"seed_{seed}" / "aae" / "eval" / "outputs" / "eval_official_results.json"),
            "official_results_file": tte_metric(mode_dir / "tte"),
        },
        "full_data": {
            "official_results_file": tte_metric(mode_dir / "full_data_tte"),
            "summary_file": str(mode_dir / "full_data_tte" / "tte_seed_pool" / f"seed_{seed}" / "tte" / "eval" / "tte_run_summary.json"),
        },
        "ood": {
            "official_results_file": tte_metric(mode_dir / "ood_tte"),
            "summary_file": str(mode_dir / "ood_tte" / "tte_seed_pool" / f"seed_{seed}" / "tte" / "eval" / "tte_run_summary.json"),
        },
    }

payload = {
    "status": "completed",
    "completed_at": datetime.now().isoformat(timespec="seconds"),
    "experiment": "refined_main_1",
    "design": "CCE -> AAE -> TTE; held-out + full-data + OOD evaluation",
    "log_file": sys.argv[2],
    "results_dir": str(root),
    "pipeline_summaries": [
        str(path) for path in sorted(root.glob("skillcat_*/skillcat_pipeline_summary.json"))
    ],
    "mode_results": mode_results,
}
(root / "main_experiment_1_refine_manifest.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY

echo "Refined Main Experiment 1 complete."
