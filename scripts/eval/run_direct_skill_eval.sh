#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"
cd "${REPO_ROOT}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"

MODEL_TAG="${MODEL_TAG:-35B}"
USER_MODEL="${USER_MODEL:-${MODEL:-Qwen3.5-35B-A3B}}"
SEED="${SEED:-41}"
DATA_PATH="${DATA_PATH:-data/spreadsheetbench_verified/spreadsheetbench_verified_400}"
EVAL_START="${EVAL_START:-200}"
EVAL_END="${EVAL_END:-400}"
WORKERS="${WORKERS:-128}"
cap_positive_int "WORKERS" 128
MAX_TURNS="${MAX_TURNS:-60}"
GENERATION_CONFIG="${GENERATION_CONFIG:-gen_config/qwen3.5_35B_122B_instruct_stable.json}"
MISSING_ONLY="${MISSING_ONLY:-0}"
SKILL_DIR="${SKILL_DIR:-}"
OUT_DIR="${OUT_DIR:-outputs_refine/direct_skill_eval}"

[[ -n "${SKILL_DIR}" ]] || die "SKILL_DIR is required"
for name in MISSING_ONLY; do
  require_zero_or_one "${name}" "${!name}"
done
require_positive_int "SEED" "${SEED}"
require_positive_int "WORKERS" "${WORKERS}"
require_positive_int "MAX_TURNS" "${MAX_TURNS}"
require_path "${DATA_PATH}"
require_path "${GENERATION_CONFIG}"
skill_name="$(require_allowed_skill_name "${SKILL_DIR}")"

LOG_DIR="${OUT_DIR}/logs"
start_log "${LOG_DIR}" "direct_skill_eval"
install_trap "Direct skill evaluation"

stage_start "Direct skill evaluation"
echo "skill=${SKILL_DIR}; skill_name=${skill_name}"
echo "user_model=${USER_MODEL}; seed=${SEED}; eval=$(range_label "${EVAL_START}" "${EVAL_END}")"
echo "out_dir=${OUT_DIR}"
check_llm_endpoint "Direct eval user model" "${USER_MODEL}"

# Direct evaluation is for ablation and analysis experiments. It evaluates the
# supplied skill without TTE routing.
skills_root="${OUT_DIR}/eval_skills"
prepare_isolated_skills_root "${SKILL_DIR}" "${skills_root}" "${skill_name}"

run_preloaded_eval \
  "Direct skill evaluation" \
  "${DATA_PATH}" \
  "${skills_root}" \
  "${USER_MODEL}" \
  "${SEED}" \
  "${EVAL_START}" \
  "${EVAL_END}" \
  "${OUT_DIR}/eval" \
  "${MAX_TURNS}" \
  "${WORKERS}" \
  "${GENERATION_CONFIG}" \
  "${MISSING_ONLY}"

python - \
  "${OUT_DIR}/direct_skill_eval_summary.json" \
  "${LOG_FILE}" \
  "${SKILL_DIR}" \
  "${skill_name}" \
  "${USER_MODEL}" \
  "${OUT_DIR}/eval/outputs/eval_official_results.json" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

summary_file, log_file, skill_dir, skill_name, user_model, metric_file = sys.argv[1:]
payload = {
    "status": "completed",
    "completed_at": datetime.now().isoformat(timespec="seconds"),
    "mode": "direct_skill_eval",
    "skill_dir": skill_dir,
    "skill_name": skill_name,
    "user_model": user_model,
    "metric_file": metric_file,
    "log_file": log_file,
}
path = Path(summary_file)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY

stage_end "Direct skill evaluation"
