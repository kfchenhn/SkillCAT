#!/usr/bin/env bash

skillcat_refine_timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

skillcat_refine_trim() {
  printf '%s' "$1" | sed -E 's#^[[:space:]]+##; s#[[:space:]]+$##'
}

skillcat_refine_slug() {
  local raw="${1:-unknown}"
  local slug
  slug="$(
    printf '%s' "${raw}" \
      | sed -E 's#[[:space:]/:,，]+#_#g; s#[^A-Za-z0-9._-]+#_#g; s#_+#_#g; s#^_+##; s#_+$##'
  )"
  [[ -n "${slug}" ]] || slug="unknown"
  printf '%s' "${slug}"
}

skillcat_refine_first_spec_tag() {
  local first="${1%%,*}"
  first="$(skillcat_refine_trim "${first}")"
  if [[ "${first}" == *:* ]]; then
    skillcat_refine_trim "${first%%:*}"
  else
    skillcat_refine_slug "${first}"
  fi
}

skillcat_refine_first_spec_model() {
  local first="${1%%,*}"
  first="$(skillcat_refine_trim "${first}")"
  if [[ "${first}" == *:* ]]; then
    skillcat_refine_trim "${first#*:}"
  else
    skillcat_refine_trim "${first}"
  fi
}

skillcat_refine_spec_count() {
  local specs="${1:-}"
  local normalized item count
  normalized="${specs//，/,}"
  count=0
  IFS=',' read -r -a items <<< "${normalized}"
  for item in "${items[@]}"; do
    item="$(skillcat_refine_trim "${item}")"
    [[ -n "${item}" ]] && count=$((count + 1))
  done
  printf '%s' "${count}"
}

skillcat_refine_repo_root() {
  local start="${1:-$(pwd)}"
  local dir
  dir="$(cd "${start}" && pwd)"
  while [[ "${dir}" != "/" ]]; do
    if [[ -f "${dir}/run_spreadsheetbench.py" && -d "${dir}/scripts" ]]; then
      printf '%s\n' "${dir}"
      return 0
    fi
    dir="$(dirname "${dir}")"
  done
  echo "Unable to locate SkillCAT repo root from ${start}" >&2
  return 1
}

skillcat_refine_default_result_dir() {
  local exp_dir="$1"
  local author_model="$2"
  local user_spec="$3"
  printf '%s/result_author_%s_user_%s\n' \
    "${exp_dir}" \
    "$(skillcat_refine_slug "${author_model}")" \
    "$(skillcat_refine_slug "$(skillcat_refine_first_spec_model "${user_spec}")")"
}

skillcat_refine_start_log() {
  local log_dir="$1"
  local prefix="${2:-run_all}"
  mkdir -p "${log_dir}"
  LOG_FILE="${LOG_FILE:-${log_dir}/${prefix}_$(date +%Y%m%d_%H%M%S).txt}"
  exec > >(tee -a "${LOG_FILE}") 2>&1
}

skillcat_refine_print_eval_summary() {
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

print(
    "[Result summary] "
    f"{label}: instances={summary.get('fully_correct_instances')}/{summary.get('total_instances')}, "
    f"instance_acc={fmt(summary.get('instance_accuracy'))}, "
    f"test_cases={summary.get('passed_test_cases')}/{summary.get('total_test_cases')}, "
    f"test_acc={fmt(summary.get('test_case_accuracy'))}, "
    f"soft={fmt(summary.get('avg_soft_score'))}, "
    f"hard={fmt(summary.get('avg_hard_score'))}"
)
PY
}

skillcat_refine_final_skill_dir() {
  local aae_out_dir="$1"
  local skill_name="$2"
  if [[ -f "${aae_out_dir}/eval_skills/${skill_name}/SKILL.md" ]]; then
    printf '%s\n' "${aae_out_dir}/eval_skills/${skill_name}"
  elif [[ -f "${aae_out_dir}/evolved/${skill_name}/SKILL.md" ]]; then
    printf '%s\n' "${aae_out_dir}/evolved/${skill_name}"
  else
    echo "Unable to find final skill under ${aae_out_dir}" >&2
    return 1
  fi
}

skillcat_refine_tte_metric_file() {
  local tte_root="$1"
  local seed="$2"
  printf '%s/tte_seed_pool/seed_%s/tte/eval/topology_aware_execution/outputs/eval_official_results.json\n' \
    "${tte_root}" "${seed}"
}

skillcat_refine_direct_metric_file() {
  local direct_out_dir="$1"
  printf '%s/eval/outputs/eval_official_results.json\n' "${direct_out_dir}"
}

skillcat_refine_prefix_csv() {
  local csv="$1"
  local count="$2"
  local normalized item picked
  normalized="${csv//，/,}"
  picked=()
  IFS=',' read -r -a items <<< "${normalized}"
  for item in "${items[@]}"; do
    item="$(skillcat_refine_trim "${item}")"
    [[ -z "${item}" ]] && continue
    picked+=("${item}")
    [[ "${#picked[@]}" -ge "${count}" ]] && break
  done
  local IFS=','
  printf '%s\n' "${picked[*]}"
}
