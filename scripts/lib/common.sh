#!/usr/bin/env bash
# Shared helpers for the refined SkillCAT pipeline.

if [[ -n "${SKILLCAT_REFINE_COMMON_SOURCED:-}" ]]; then
  return 0
fi
SKILLCAT_REFINE_COMMON_SOURCED=1

SKILLCAT_REFINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${SKILLCAT_REFINE_DIR}/.." && pwd)"
SPREADSHEET_SKILL_NAMES=("xlsx" "xlsx-122B" "xlsx-35B")

skillcat_timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

stage_start() {
  echo
  echo ">>>> [$(skillcat_timestamp)] START: $*"
}

stage_end() {
  echo "<<<< [$(skillcat_timestamp)] END: $*"
}

stage_skip() {
  echo
  echo "---- [$(skillcat_timestamp)] SKIP: $*"
}

print_eval_summary() {
  local label="$1"
  local results_file="$2"
  if [[ ! -f "${results_file}" ]]; then
    echo "[Result summary] ${label}: missing ${results_file}" >&2
    return 0
  fi
  python - "${label}" "${results_file}" <<'PY'
import json
import sys
from pathlib import Path

label = sys.argv[1]
path = Path(sys.argv[2])
payload = json.loads(path.read_text(encoding="utf-8"))
summary = payload.get("summary") or payload.get("official_summary") or {}

def fmt(value):
    if value is None:
        return "NA"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(value)

total_instances = summary.get("total_instances")
fully_correct = summary.get("fully_correct_instances")
passed_cases = summary.get("passed_test_cases")
total_cases = summary.get("total_test_cases")
print(
    "[Result summary] "
    f"{label}: instances={fully_correct}/{total_instances}, "
    f"instance_acc={fmt(summary.get('instance_accuracy'))}, "
    f"test_cases={passed_cases}/{total_cases}, "
    f"test_acc={fmt(summary.get('test_case_accuracy'))}, "
    f"soft={fmt(summary.get('avg_soft_score'))}, "
    f"hard={fmt(summary.get('avg_hard_score'))}"
)
PY
}

print_batch_progress() {
  local label="$1"
  local done="$2"
  local total="$3"
  local width="${4:-24}"
  if [[ "${total}" -le 0 ]]; then
    total=1
  fi
  local filled=$(( done * width / total ))
  local empty=$(( width - filled ))
  local bar_done bar_empty
  bar_done="$(printf '%*s' "${filled}" '' | tr ' ' '#')"
  bar_empty="$(printf '%*s' "${empty}" '' | tr ' ' '-')"
  printf '[Batch progress] %s [%s%s] %s/%s\n' "${label}" "${bar_done}" "${bar_empty}" "${done}" "${total}"
}

die() {
  echo "error: $*" >&2
  exit 1
}

start_log() {
  local log_dir="$1"
  local prefix="$2"
  mkdir -p "${log_dir}"
  LOG_FILE="${LOG_FILE:-${log_dir}/${prefix}_$(date +%Y%m%d_%H%M%S).txt}"
  mkdir -p "$(dirname "${LOG_FILE}")"
  exec > >(tee -a "${LOG_FILE}") 2>&1
}

trap_status() {
  local status="$?"
  local label="${SKILLCAT_TRAP_LABEL:-SkillCAT refine run}"
  if [[ "${status}" -eq 0 ]]; then
    stage_end "${label}"
  else
    echo "<<<< [$(skillcat_timestamp)] FAIL(${status}): ${label}" >&2
  fi
}

install_trap() {
  SKILLCAT_TRAP_LABEL="$1"
  trap trap_status EXIT
}

cleanup_libreoffice_for_paths() {
  local label="$1"
  shift || true
  local paths=()
  local path

  for path in "$@"; do
    [[ -n "${path}" ]] && paths+=("${path}")
  done
  if [[ "${#paths[@]}" -eq 0 ]]; then
    return 0
  fi

  # Clean up only LibreOffice processes tied to these work/output paths. Check
  # process working directories as well, because an agent may launch soffice
  # with a relative output path that does not appear in the command line.
  if ! python - "${label}" "${paths[@]}" <<'PY'
import os
import sys
import time
from pathlib import Path

from scripts.lib.libreoffice_cleanup import (
    remove_profile_dirs,
    remove_stale_lock_files,
    scoped_libreoffice_pids,
    terminate_scoped_libreoffice,
)

label = sys.argv[1]
paths = [Path(item) for item in sys.argv[2:] if item]
grace_seconds = float(os.getenv("SKILLCAT_LIBREOFFICE_CLEANUP_GRACE_SECONDS", "5"))
deadline = time.monotonic() + max(0.0, grace_seconds)

pids = scoped_libreoffice_pids(paths)
while pids and time.monotonic() < deadline:
    time.sleep(0.25)
    pids = scoped_libreoffice_pids(paths)

if not pids:
    removed = remove_stale_lock_files(paths)
    if removed:
        print(f"[skillcat cleanup] {label}: removed {removed} stale LibreOffice lock file(s)", flush=True)
    raise SystemExit(0)

print(
    f"[skillcat cleanup] {label}: terminating scoped LibreOffice residual pids: "
    + ",".join(str(pid) for pid in pids),
    flush=True,
)
terminated, remaining, profiles = terminate_scoped_libreoffice(paths, wait_seconds=grace_seconds)
removed_profiles = remove_profile_dirs(profiles)
if removed_profiles:
    print(f"[skillcat cleanup] {label}: removed {removed_profiles} scoped LibreOffice profile dir(s)", flush=True)
if remaining:
    print(
        f"[skillcat cleanup] {label}: residual scoped LibreOffice pids remain: "
        + ",".join(str(pid) for pid in remaining),
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)

removed = remove_stale_lock_files(paths)
if removed:
    print(f"[skillcat cleanup] {label}: removed {removed} stale LibreOffice lock file(s)", flush=True)
PY
  then
    echo "warning: scoped LibreOffice cleanup failed for ${label}" >&2
  fi
}

require_path() {
  local path="$1"
  [[ -e "${path}" ]] || die "required path missing: ${path}"
}

require_file() {
  local path="$1"
  [[ -f "${path}" ]] || die "required file missing: ${path}"
}

require_positive_int() {
  local name="$1"
  local value="$2"
  [[ "${value}" =~ ^[0-9]+$ && "${value}" -ge 1 ]] || die "${name} must be a positive integer, got: ${value}"
}

cap_positive_int() {
  local name="$1"
  local cap="$2"
  local value="${!name:-}"
  [[ "${cap}" =~ ^[0-9]+$ && "${cap}" -ge 1 ]] || die "invalid cap for ${name}: ${cap}"
  [[ "${value}" =~ ^[0-9]+$ && "${value}" -ge 1 ]] || die "${name} must be a positive integer, got: ${value}"

  local numeric=$((10#${value}))
  if [[ "${numeric}" -gt "${cap}" ]]; then
    echo "warning: ${name}=${numeric} is capped to ${cap} for stable spreadsheet execution" >&2
    printf -v "${name}" '%s' "${cap}"
  else
    printf -v "${name}" '%s' "${numeric}"
  fi
}

require_nonnegative_int() {
  local name="$1"
  local value="$2"
  [[ "${value}" =~ ^[0-9]+$ ]] || die "${name} must be a non-negative integer, got: ${value}"
}

require_zero_or_one() {
  local name="$1"
  local value="$2"
  case "${value}" in
    0|1) ;;
    *) die "${name} must be 0 or 1, got: ${value}" ;;
  esac
}

check_llm_endpoint() {
  local label="$1"
  local model="$2"
  local base_url="${OPENAI_BASE_URL:-}"
  local api_key="${OPENAI_API_KEY:-EMPTY}"
  local timeout_seconds="${SKILLCAT_LLM_HEALTHCHECK_TIMEOUT:-5}"

  [[ "${CHECK_LLM_ENDPOINT:-1}" == "1" ]] || return 0
  [[ -n "${base_url}" ]] || die "${label}: OPENAI_BASE_URL is empty"

  stage_start "${label}: LLM endpoint healthcheck"
  python - "${label}" "${base_url}" "${api_key}" "${model}" "${timeout_seconds}" <<'PY'
import sys

from openai import OpenAI

label, base_url, api_key, model, timeout = sys.argv[1:]
try:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=float(timeout))
    models = client.models.list()
    model_ids = [item.id for item in models.data]
except Exception as exc:
    raise SystemExit(f"{label}: cannot reach LLM endpoint {base_url}: {type(exc).__name__}: {exc}")

if model and model_ids and model not in model_ids:
    print(
        f"{label}: warning: endpoint reachable but model {model!r} was not listed; "
        "continuing because some OpenAI-compatible servers do not report all aliases.",
        flush=True,
    )
else:
    print(f"{label}: endpoint reachable: {base_url}", flush=True)
PY
  stage_end "${label}: LLM endpoint healthcheck"
}

normalize_csv_to_array() {
  local raw="$1"
  local -n out="$2"
  local item
  raw="${raw//，/,}"
  IFS=',' read -r -a out <<< "${raw}"
  local filtered=()
  for item in "${out[@]}"; do
    item="${item//[[:space:]]/}"
    [[ -n "${item}" ]] && filtered+=("${item}")
  done
  out=("${filtered[@]}")
}

range_label() {
  local start_idx="$1"
  local end_idx="$2"
  if [[ -n "${end_idx}" ]]; then
    printf '%s:%s' "${start_idx}" "${end_idx}"
  else
    printf '%s:all' "${start_idx}"
  fi
}

resolve_start_skill_dir() {
  local mode="$1"
  local model_tag="$2"
  local explicit="${3:-}"
  if [[ -n "${explicit}" ]]; then
    printf '%s' "${explicit}"
    return 0
  fi
  case "${mode}" in
    deepening) printf '%s' "spreadsheet_agent/skills/xlsx" ;;
    creation) printf '%s' "spreadsheet_agent/skills/xlsx-${model_tag}" ;;
    *) die "SKILLCAT_MODE must be deepening or creation, got: ${mode}" ;;
  esac
}

require_allowed_skill_name() {
  local skill_dir="$1"
  local name="${skill_dir##*/}"
  case "${name}" in
    xlsx|xlsx-35B|xlsx-122B)
      require_file "${skill_dir}/SKILL.md"
      printf '%s' "${name}"
      ;;
    *) die "spreadsheet skill name must be xlsx, xlsx-35B, or xlsx-122B; got: ${name}" ;;
  esac
}

prepare_isolated_skills_root() {
  local source_skill_dir="$1"
  local target_root="$2"
  local selected_name="$3"
  local skill_name

  require_file "${source_skill_dir}/SKILL.md"
  rm -rf "${target_root}"
  mkdir -p "${target_root}"
  for skill_name in "${SPREADSHEET_SKILL_NAMES[@]}"; do
    mkdir -p "${target_root}/${skill_name}"
    if [[ "${skill_name}" == "${selected_name}" ]]; then
      cp -R "${source_skill_dir}/." "${target_root}/${skill_name}/"
      find "${target_root}/${skill_name}" \
        \( -type d -name '__pycache__' -o -type d -name '.pytest_cache' -o -type d -name '.mypy_cache' -o -type d -name '.ruff_cache' \) \
        -prune -exec rm -rf {} + 2>/dev/null || true
      find "${target_root}/${skill_name}" \
        \( -type f -name '*.pyc' -o -type f -name '*.pyo' \) \
        -delete 2>/dev/null || true
    else
      printf '%s\n' \
        "# Stub skill" \
        "" \
        "This placeholder satisfies run_spreadsheetbench.py skill root validation." \
        "It has no YAML frontmatter, so cli_skill_preloaded will not load it." \
        > "${target_root}/${skill_name}/SKILL.md"
    fi
  done
}

run_output_postprocess() {
  local label="$1"
  local data_path="$2"
  local output_dir="$3"
  local start_idx="$4"
  local end_idx="$5"
  local workers="${6:-4}"
  local mode="${7:-full}"
  local end_args=()
  local post_workers="${SKILLCAT_POSTPROCESS_WORKERS:-${workers}}"
  local recalc_policy="${SKILLCAT_POSTPROCESS_RECALC_POLICY:-full}"
  local recalc_timeout="${SKILLCAT_POSTPROCESS_RECALC_TIMEOUT_SECONDS:-45}"
  local max_recalc_instances="${SKILLCAT_MAX_RECALC_INSTANCES:-64}"
  local max_recalc_seconds="${SKILLCAT_RECALC_TIME_BUDGET_SECONDS:-0}"

  if [[ -n "${end_idx}" ]]; then
    end_args=(--end-idx "${end_idx}")
  fi
  if ! [[ "${post_workers}" =~ ^[0-9]+$ && "${post_workers}" -ge 1 ]]; then
    echo "warning: invalid SKILLCAT_POSTPROCESS_WORKERS=${post_workers}; fallback to 4" >&2
    post_workers="4"
  fi
  if [[ "${post_workers}" -gt 8 ]]; then
    post_workers="8"
  fi
  # LibreOffice recalculation uses isolated temporary profiles. Eight workers
  # reduce postprocessing time while remaining conservative.
  export SKILLCAT_LIBREOFFICE_WORKERS="${SKILLCAT_LIBREOFFICE_WORKERS:-8}"

  stage_start "${label}"
  echo "[skillcat postprocess] policy=${recalc_policy}, timeout=${recalc_timeout}s, max_recalc=${max_recalc_instances}, budget=${max_recalc_seconds}s, lo_workers=${SKILLCAT_LIBREOFFICE_WORKERS}"
  set +e
  python scripts/eval/postprocess_outputs_refine.py \
    --data-path "${data_path}" \
    --output-dir "${output_dir}" \
    --start-idx "${start_idx}" \
    "${end_args[@]}" \
    --workers "${post_workers}" \
    --mode "${mode}" \
    --recalc-policy "${recalc_policy}" \
    --recalc-timeout-seconds "${recalc_timeout}" \
    --max-recalc-instances "${max_recalc_instances}" \
    --max-recalc-seconds "${max_recalc_seconds}" \
    --report-file "${output_dir}/skillcat_output_postprocess_report.json"
  local status="$?"
  set -e
  cleanup_libreoffice_for_paths "${label}" "${output_dir}"
  if [[ "${status}" -ne 0 ]]; then
    return "${status}"
  fi
  stage_end "${label}"
}

run_official_eval() {
  local label="$1"
  local data_path="$2"
  local output_dir="$3"
  local results_file="$4"
  local start_idx="$5"
  local end_idx="$6"
  local end_args=()

  if [[ -n "${end_idx}" ]]; then
    end_args=(--end_idx "${end_idx}")
  fi
  stage_start "${label}"
  python evaluate_with_official.py \
    --data_path "${data_path}" \
    --output_dir "${output_dir}" \
    --results_file "${results_file}" \
    --start_idx "${start_idx}" \
    "${end_args[@]}" \
    --verbose
  stage_end "${label}"
}

run_preloaded_eval() {
  local label="$1"
  local data_path="$2"
  local skills_root="$3"
  local model="$4"
  local seed="$5"
  local start_idx="$6"
  local end_idx="$7"
  local eval_dir="$8"
  local max_turns="$9"
  local workers="${10}"
  local generation_config="${11}"
  local missing_only="${12:-0}"
  local end_args=()
  local missing_args=()

  if [[ -n "${end_idx}" ]]; then
    end_args=(--end_idx "${end_idx}")
  fi
  if [[ "${missing_only}" == "1" ]]; then
    missing_args=(--missing_only)
  fi

  mkdir -p "${eval_dir}/outputs" "${eval_dir}/work" "${eval_dir}/logs"
  stage_start "${label}: run_spreadsheetbench"
  python run_spreadsheetbench.py \
    --data_path "${data_path}" \
    --model "${model}" \
    --agent cli_skill_preloaded \
    --skills_dir "${skills_root}" \
    --log_dir "${eval_dir}/logs" \
    --log_format markdown \
    --working_dir "${eval_dir}/work" \
    --output_dir "${eval_dir}/outputs" \
    --results_file "${eval_dir}/outputs/results.json" \
    --max_turns "${max_turns}" \
    --workers "${workers}" \
    --seeds "${seed}" \
    --generation_config "${generation_config}" \
    --start_idx "${start_idx}" \
    "${end_args[@]}" \
    "${missing_args[@]}"
  stage_end "${label}: run_spreadsheetbench"

  run_output_postprocess "${label}: output postprocess" "${data_path}" "${eval_dir}/outputs" "${start_idx}" "${end_idx}" "${workers}"
  run_official_eval "${label}: official evaluator" "${data_path}" "${eval_dir}/outputs" "${eval_dir}/outputs/eval_official_results.json" "${start_idx}" "${end_idx}"
  print_eval_summary "${label}" "${eval_dir}/outputs/eval_official_results.json"
  python scripts/eval/diagnose_eval_outputs.py --label "${label}" --eval-dir "${eval_dir}"
  cleanup_libreoffice_for_paths "${label}: final cleanup" "${eval_dir}/work" "${eval_dir}/outputs"
}
