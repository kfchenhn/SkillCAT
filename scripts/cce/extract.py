#!/usr/bin/env python3
"""SkillCAT CCE extraction with Trace2Skill-aligned fallbacks.

CCE derives its value from causal comparisons between successful and failed
trajectories for the same task. All-success and all-failure tasks have no such
contrast, so they fall back to single-trajectory Trace2Skill records without
fabricating causal_watershed or contrastive_evidence fields.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.skillcat_cce_scripts import cce_extract as base  # noqa: E402
from analysis.error_analysis_agent import run_error_analysis as run_agentic_error_analysis  # noqa: E402
from analysis.report_parsing import parse_error_items  # noqa: E402
from analysis.run_error_analysis import (  # noqa: E402
    build_instance_index,
    find_gold_file,
    find_work_dir,
    setup_analysis_dir,
)

CONTRASTIVE_PROMPT_VERSION = "skillcat_cce_contrastive_v3"
TRACE2SKILL_FALLBACK_PROMPT_VERSION = "trace2skill_single_trajectory_fallback_v1"
TRACE2SKILL_AGENTIC_ERROR_PROMPT_VERSION = "trace2skill_agentic_error_v1"
MAX_ITEMS_PER_RECORD = base.MAX_ITEMS_PER_RECORD
RAW_RESPONSE_ERROR_CHARS = base.RAW_RESPONSE_ERROR_CHARS
AGENTIC_ERROR_WORKER_CAP = 8


def record_source_for_mode(mode: str) -> str:
    """Downstream Trace2Skill combined evolver only understands error/success."""
    return "success" if mode == "fallback_success" else "error"


def prompt_version_for_mode(mode: str) -> str:
    if mode == "contrastive":
        return CONTRASTIVE_PROMPT_VERSION
    return TRACE2SKILL_FALLBACK_PROMPT_VERSION


def evidence_type_for_mode(mode: str) -> str:
    if mode == "contrastive":
        return "skillcat_contrastive_causal"
    return "trace2skill_single_trajectory"


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def iter_item_candidates(items: object) -> list[dict]:
    if isinstance(items, dict):
        return [items]
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def validate_item_for_mode(item: dict, mode: str) -> dict | None:
    """Validate item types so fallback records do not gain CCE-only semantics."""
    normalized = dict(item)
    item_type = str(normalized.get("type", "") or "").strip()

    if mode == "fallback_success":
        if not item_type:
            normalized["type"] = "success_memory"
            return normalized
        return normalized if item_type == "success_memory" else None

    if mode == "fallback_error":
        if not item_type:
            normalized["type"] = "failure_cause"
            return normalized
        return normalized if item_type in {"failure_cause", "failure_memory"} else None

    if item_type not in {"failure_cause", "failure_memory"}:
        normalized["type"] = "failure_cause"
    return normalized


def prepare_items_for_evolver(items: object, parsed: dict, example: dict) -> list[dict]:
    """Attach causal evidence while keeping fallback records single-trajectory."""
    mode = example["mode"]
    normalized: list[dict] = []
    for item in iter_item_candidates(items):
        valid_item = validate_item_for_mode(item, mode)
        if valid_item is not None:
            normalized.append(valid_item)
    normalized = normalized[:MAX_ITEMS_PER_RECORD]

    if mode != "contrastive":
        return normalized

    causal = str(parsed.get("causal_watershed", "") or "").strip()
    contrastive_evidence = str(parsed.get("contrastive_evidence", "") or "").strip()
    contrastive_value = str(parsed.get("contrastive_value", "") or "").strip()
    if not normalized and (causal or contrastive_evidence or contrastive_value):
        normalized.append(
            {
                "type": "failure_cause",
                "number": 1,
                "title": "CCE Causal Watershed",
                "description": "Same-task success/failure contrast identified a causal skill gap",
                "content": "",
                "relation_to_skill": "Encode the causal difference as concise future-task guidance",
            }
        )
    if not normalized:
        return normalized

    first = dict(normalized[0])
    original_content = str(first.get("content", "") or "").strip()
    evidence_parts = []
    if contrastive_value:
        evidence_parts.append(f"SkillCAT contrastive value: {contrastive_value}")
    if causal:
        evidence_parts.append(f"CCE causal watershed: {causal}")
    if contrastive_evidence:
        evidence_parts.append(f"Success-vs-failure evidence: {contrastive_evidence}")
    if original_content:
        evidence_parts.append(f"Generalizable lesson: {original_content}")
    if evidence_parts:
        first["content"] = "\n".join(evidence_parts)
    if not str(first.get("title", "") or "").strip():
        first["title"] = "CCE Causal Watershed"
    if not str(first.get("description", "") or "").strip():
        first["description"] = "Same-task success/failure contrast identified a causal skill gap"
    normalized[0] = first
    return normalized


def select_fallback_examples(
    candidates: list[tuple[str, dict]],
    task_id: str,
    mode: str,
    fallback_selection: str,
    fallback_random_seed: str | None,
) -> list[tuple[str, dict, str]]:
    """Keep one fallback trajectory per task to avoid duplicate seed evidence."""
    seed, result = base.select_fallback_candidate(
        candidates,
        task_id,
        mode,
        fallback_selection,
        fallback_random_seed,
    )
    if fallback_selection == "random":
        reason = (
            "all sampled trajectories succeeded: randomly selected one successful "
            "trajectory for Trace2Skill single-trajectory success evidence"
            if mode == "fallback_success"
            else "all sampled trajectories failed: randomly selected one failed "
            "trajectory for Trace2Skill single-trajectory error evidence"
        )
    else:
        reason = (
            "all sampled trajectories succeeded: selected highest-scoring "
            "Trace2Skill single-trajectory success evidence"
            if mode == "fallback_success"
            else "all sampled trajectories failed: selected highest-scoring "
            "Trace2Skill single-trajectory error evidence"
        )
    return [(seed, result, reason)]


def build_examples(
    eval_dir: Path,
    logs_dir: Path,
    sample: int | None,
    include_fallback: bool = False,
    pair_strategy: str = "random",
    fallback_selection: str = "random",
    fallback_random_seed: str | None = None,
    pair_random_seed: str | None = None,
) -> list[dict]:
    """Build CCE and fallback examples.

    Mixed-outcome tasks retain same-task success/failure pairs. All-success and
    all-failure tasks contribute one seed as single-trajectory fallback
    evidence because no contrast exists.
    """
    by_task = base.load_eval_results(eval_dir)
    examples: list[dict] = []
    missing_logs = 0

    for task_id, seed_results in sorted(by_task.items()):
        successes = [
            (seed, result)
            for seed, result in sorted(seed_results.items())
            if result.get("success") is True
        ]
        failures = [
            (seed, result)
            for seed, result in sorted(seed_results.items())
            if result.get("success") is not True
        ]

        if successes and failures:
            if pair_strategy == "all_mixed":
                selected_pairs = [
                    (success_seed, success_result, failure_seed, failure_result)
                    for success_seed, success_result in successes
                    for failure_seed, failure_result in failures
                ]
                selection_reason = "mixed outcomes: all observed success/failure pairs"
            elif pair_strategy == "random":
                # Paper default (Sec. 3.2 and Supplementary Material): randomly
                # sample one trajectory from the success set and one from the
                # failure set of the same task. The seed is derived per task so
                # the choice is deterministic across reruns.
                rng = random.Random(f"skillcat_cce_pair:{pair_random_seed}:{task_id}")
                success_seed, success_result = rng.choice(successes)
                failure_seed, failure_result = rng.choice(failures)
                selected_pairs = [(success_seed, success_result, failure_seed, failure_result)]
                selection_reason = "mixed outcomes: randomly sampled same-task success/failure pair"
            else:  # best_nearmiss (optional engineering variant)
                success_seed, success_result = max(successes, key=lambda item: base.result_score(item[1]))
                failure_seed, failure_result = max(failures, key=lambda item: base.result_score(item[1]))
                selected_pairs = [(success_seed, success_result, failure_seed, failure_result)]
                selection_reason = "mixed outcomes: best success vs nearest failed trajectory"

            for success_seed, success_result, failure_seed, failure_result in selected_pairs:
                success_log = base.find_log(logs_dir, success_seed, task_id, passed=True)
                failure_log = base.find_log(logs_dir, failure_seed, task_id, passed=False)
                if success_log is None or failure_log is None:
                    missing_logs += 1
                    continue
                examples.append(
                    {
                        "mode": "contrastive",
                        "task_id": task_id,
                        "success_seed": success_seed,
                        "failure_seed": failure_seed,
                        "success_result": success_result,
                        "failure_result": failure_result,
                        "success_log": success_log,
                        "failure_log": failure_log,
                        "selection_reason": selection_reason,
                    }
                )
            continue

        if successes:
            if not include_fallback:
                continue
            for success_seed, success_result, selection_reason in select_fallback_examples(
                successes,
                task_id,
                "fallback_success",
                fallback_selection,
                fallback_random_seed,
            ):
                success_log = base.find_log(logs_dir, success_seed, task_id, passed=True)
                if success_log is None:
                    missing_logs += 1
                    continue
                examples.append(
                    {
                        "mode": "fallback_success",
                        "task_id": task_id,
                        "success_seed": success_seed,
                        "success_result": success_result,
                        "success_log": success_log,
                        "selection_reason": selection_reason,
                    }
                )
            continue

        if failures:
            if not include_fallback:
                continue
            for failure_seed, failure_result, selection_reason in select_fallback_examples(
                failures,
                task_id,
                "fallback_error",
                fallback_selection,
                fallback_random_seed,
            ):
                failure_log = base.find_log(logs_dir, failure_seed, task_id, passed=False)
                if failure_log is None:
                    missing_logs += 1
                    continue
                examples.append(
                    {
                        "mode": "fallback_error",
                        "task_id": task_id,
                        "failure_seed": failure_seed,
                        "failure_result": failure_result,
                        "failure_log": failure_log,
                        "selection_reason": selection_reason,
                    }
                )

    if missing_logs:
        print(
            f"Warning: skipped {missing_logs} candidate CCE example(s) because matching logs were not found.",
            file=sys.stderr,
        )
    return examples[:sample] if sample is not None else examples


def build_contrastive_prompt(example: dict, max_log_chars: int) -> list[dict[str, str]]:
    task_id = example["task_id"]
    success_log = base.truncate_middle(
        example["success_log"].read_text(encoding="utf-8", errors="replace"),
        max_log_chars,
    )
    failure_log = base.truncate_middle(
        example["failure_log"].read_text(encoding="utf-8", errors="replace"),
        max_log_chars,
    )
    success_result = json.dumps(example["success_result"], ensure_ascii=False, indent=2)
    failure_result = json.dumps(example["failure_result"], ensure_ascii=False, indent=2)

    system_prompt = """You are the SkillCAT CCE (Contrastive Causal Extraction) analyst.
Your distinctive value is causal evidence from a same-task success/failure comparison across seeds.
Find the causal watershed: the concrete observation, decision, code choice, or verification step that made the success pass and the failure fail.
Do not extract ordinary single-trajectory Trace2Skill memories here. Every useful item must be supported by both sides of the contrast.
Return only valid JSON. Write all JSON string values in English."""

    user_prompt = f"""Analyze this same-task success/failure pair.

Task ID: {task_id}
Successful trajectory seed: {example['success_seed']}
Failed trajectory seed: {example['failure_seed']}
Selection reason: {example.get('selection_reason', '')}

Successful official evaluation result:
```json
{success_result}
```

Failed official evaluation result:
```json
{failure_result}
```

Successful trajectory:
```markdown
{success_log}
```

Failed trajectory:
```markdown
{failure_log}
```

Return one JSON object with this schema:
{{
  "causal_watershed": "1-3 sentences naming the key point where success and failure diverged",
  "contrastive_evidence": "Concrete evidence from both trajectories proving this difference is causal, not incidental",
  "contrastive_value": "Why this CCE evidence is stronger or more actionable than a single Trace2Skill trajectory memory",
  "items": [
    {{
      "type": "failure_cause",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence description of the causal failure mechanism",
      "content": "Generalizable rule: success did X while failure did Y, so future agents should do Z",
      "relation_to_skill": "How the skill should encode this causal contrast"
    }},
    {{
      "type": "failure_memory",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence contrastive lesson",
      "content": "Actionable prevention or verification habit grounded in the success-vs-failure contrast",
      "skill_reflection": "Suggested direction for updating the skill document"
    }}
  ]
}}

Constraints:
- Produce at most 3 items.
- Each item must explicitly reflect the contrast: what the successful run did and what the failed run missed or did differently.
- Focus on reusable spreadsheet-agent behavior: inspecting workbook structure, locating answer cells, formulas vs static values, formula construction, date/format handling, recalculation, and data_only verification.
- If no causal contrast is supported by both trajectories, return empty items rather than generic single-run advice.
- Ignore incidental environment issues, file paths, API/model behavior, timeouts, and unrelated exploration unless they directly caused the wrong workbook output.
- Do not invent facts not shown in the trajectories or official results.
- Return JSON only. Do not wrap it in markdown. Do not write Chinese text in JSON values."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_fallback_prompt(example: dict, max_log_chars: int) -> list[dict[str, str]]:
    """Build a Trace2Skill fallback from one trajectory without contrast."""
    task_id = example["task_id"]
    mode = example["mode"]
    if mode != "fallback_success":
        raise ValueError("build_fallback_prompt is only used for fallback_success")

    log_text = base.truncate_middle(
        example["success_log"].read_text(encoding="utf-8", errors="replace"),
        max_log_chars,
    )
    system_prompt = """You are an expert in AI agent trajectory analysis for spreadsheet manipulation tasks.
This is a Trace2Skill all-success fallback: no success/failure contrast exists for this task.

Given one successful agent chat log, produce two things:
1. A Lean Solution Path: the minimal, clean sequence of reasoning and actions that led to success. Strip out failed attempts, wrong turns, dead ends, and self-corrections.
2. Success Memory Items: generalizable lessons that could help an agent solve similar tasks in the future.

Your analysis must be evidence-driven. Every lean-path step and every success memory must be traceable to the log.
Do not write SkillCAT causal_watershed, contrastive_evidence, or compare against imaginary failures.
Return only valid JSON. Write all JSON string values in English."""
    user_prompt = f"""Task ID: {task_id}
Successful trajectory seed: {example['success_seed']}
Selection reason: {example.get('selection_reason', '')}

Successful trajectory:
```markdown
{log_text}
```

Return JSON:
{{
  "lean_solution_path": [
    {{
      "step": 1,
      "title": "Short action title",
      "content": "Concrete action or observation from the winning path"
    }}
  ],
  "items": [
    {{
      "type": "success_memory",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence description of the successful behavior",
      "content": "Reusable success strategy, check, decision, or verification habit"
    }}
  ]
}}

Constraints:
- Produce at most 3 items.
- Treat this exactly as Trace2Skill success evidence from one successful trajectory.
- Do not infer causal contrast, failed behavior, missing guidance, ground truth, gold examples, or expected answers.
- Do not fabricate steps; every lean-path step must correspond to a real action or decision visible in the log.
- Do not include failed attempts in the lean solution path.
- Ignore incidental paths, environment details, and one-off exploration.
- Return JSON only. Do not wrap it in markdown. Do not write Chinese text in JSON values."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def analyze_example(
    example: dict,
    args: argparse.Namespace,
    client: OpenAI,
    generation_config: dict,
) -> dict:
    if example["mode"] == "contrastive":
        messages = build_contrastive_prompt(example, args.max_log_chars)
    else:
        messages = build_fallback_prompt(example, args.max_log_chars)

    request_kwargs = dict(generation_config)
    request_kwargs.pop("model", None)
    request_kwargs.pop("messages", None)
    response = base.create_completion_with_retry(client, args, messages, request_kwargs)
    content, _ = base.parse_chat_completion_response(response)
    try:
        parsed = base.extract_json_object(content)
    except Exception as exc:
        snippet = content[:RAW_RESPONSE_ERROR_CHARS]
        raise ValueError(f"{exc}; raw_response_prefix={snippet!r}") from exc

    mode = example["mode"]
    items = prepare_items_for_evolver(parsed.get("items", []), parsed, example)
    source_bits = [mode, example["task_id"]]
    if "success_seed" in example:
        source_bits.append(str(example["success_seed"]))
    if "failure_seed" in example:
        source_bits.append(str(example["failure_seed"]))

    record = {
        "instance_id": example["task_id"],
        "source_file": "_".join(source_bits) + ".json",
        "record_source": record_source_for_mode(mode),
        "cce_mode": mode,
        "evidence_type": evidence_type_for_mode(mode),
        "prompt_version": prompt_version_for_mode(mode),
        "selection_reason": example.get("selection_reason", ""),
        "items": items,
    }
    if "success_seed" in example:
        record["success_seed"] = example["success_seed"]
    if "failure_seed" in example:
        record["failure_seed"] = example["failure_seed"]
    if mode == "contrastive":
        record["causal_watershed"] = parsed.get("causal_watershed", "")
        record["contrastive_evidence"] = parsed.get("contrastive_evidence", "")
        record["contrastive_value"] = parsed.get("contrastive_value", "")
    return record


def analyze_fallback_error_agentic(
    example: dict,
    args: argparse.Namespace,
    instance_index: dict[str, dict],
) -> dict:
    """Run Trace2Skill-style ReAct diagnosis and minimal-fix verification."""
    if not args.data_path or not args.work_dir:
        raise ValueError("fallback_error agentic analysis requires --data_path and --work_dir")

    task_id = str(example["task_id"])
    failure_seed = str(example["failure_seed"])
    output_id = f"{safe_name(task_id)}_{safe_name(failure_seed)}"
    analysis_root = args.agentic_error_dir or (args.output.parent / "agentic_error_analysis")
    analysis_dir = analysis_root / output_id
    report_path = analysis_dir / "analysis_report.md"

    if report_path.is_file():
        report = report_path.read_text(encoding="utf-8", errors="replace")
    else:
        seed_work_root = Path(args.work_dir) / failure_seed
        if not seed_work_root.is_dir():
            seed_work_root = Path(args.work_dir)
        agent_work_path = find_work_dir(str(seed_work_root), task_id)

        instance_meta = instance_index.get(task_id)
        answer_position = None
        gold_path = None
        if instance_meta:
            answer_position = instance_meta.get("answer_position") or None
            gold_path = find_gold_file(str(args.data_path), instance_meta)

        created_dir = setup_analysis_dir(
            output_dir=str(analysis_root),
            instance_id=output_id,
            log_path=str(example["failure_log"]),
            agent_work_path=agent_work_path,
            gold_path=gold_path,
        )
        log_content = example["failure_log"].read_text(encoding="utf-8", errors="replace")
        report = run_agentic_error_analysis(
            analysis_dir=os.path.abspath(created_dir),
            agent_log_content=log_content,
            model=args.model,
            answer_position=answer_position,
            max_turns=args.agentic_error_max_turns,
            base_url=args.base_url,
            api_key=args.api_key,
            generation_config=base.parse_generation_config(args.generation_config),
            llm_client=args.llm_client,
            api_chat_config=args.api_chat_config,
            verbose=args.agentic_error_verbose,
        )
        report_path.write_text(report, encoding="utf-8")

    pass_flag = report_path.parent / "evaluate_passed.flag"
    if not pass_flag.exists():
        raise ValueError(
            "agentic error analysis did not validate a minimal fix with PASS evaluation"
        )

    items = []
    for item in parse_error_items(report):
        valid_item = validate_item_for_mode(item, "fallback_error")
        if valid_item is not None:
            items.append(valid_item)
    items = items[:MAX_ITEMS_PER_RECORD]
    if not items:
        raise ValueError("agentic error analysis produced no parseable failure items")

    return {
        "instance_id": task_id,
        "source_file": f"fallback_error_{task_id}_{failure_seed}.json",
        "record_source": "error",
        "cce_mode": "fallback_error",
        "evidence_type": "trace2skill_agentic_error",
        "prompt_version": TRACE2SKILL_AGENTIC_ERROR_PROMPT_VERSION,
        "selection_reason": example.get("selection_reason", ""),
        "failure_seed": failure_seed,
        "analysis_report": str(report_path),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillCAT CCE contrastive extraction")
    parser.add_argument("--eval_dir", required=True, type=Path, help="Directory containing seed_*/eval_official_results.json")
    parser.add_argument("--logs_dir", required=True, type=Path, help="Root directory containing seed_* trajectory logs")
    parser.add_argument("--output", required=True, type=Path, help="Output error/CCE records JSON")
    parser.add_argument("--success_output", required=True, type=Path, help="Output fallback-success records JSON")
    parser.add_argument("--model", required=True, help="OpenAI-compatible model name")
    parser.add_argument("--base_url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", default=None, help="API key")
    parser.add_argument("--llm_client", default="openai", choices=["openai", "api_chat"], help="Error Analyst LLM client")
    parser.add_argument("--api_chat_config", default="config/llm_api.json", help="ApiChat config path")
    parser.add_argument("--generation_config", default=None, help="JSON string or JSON file path")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent CCE requests")
    parser.add_argument("--request_retries", type=int, default=3, help="Retries after an individual CCE request fails")
    parser.add_argument("--max_log_chars", type=int, default=24000, help="Maximum trajectory characters sent to the model")
    parser.add_argument("--sample", type=int, default=None, help="Analyze only the first N examples")
    parser.add_argument(
        "--pair_strategy",
        choices=["random", "best_nearmiss", "all_mixed"],
        default="random",
        help=(
            "CCE pairing strategy. 'random' (paper default) samples one success and "
            "one failure trajectory per task; 'best_nearmiss' picks the highest-scoring "
            "success and nearest-miss failure; 'all_mixed' enumerates every pair."
        ),
    )
    parser.add_argument(
        "--include_fallback",
        action="store_true",
        help="Include single-trajectory fallbacks for all-success and all-failure tasks.",
    )
    parser.add_argument(
        "--fallback_selection",
        choices=["random", "best_score"],
        default="random",
        help="Fallback selection for uniform-outcome tasks; random selects one matching seed.",
    )
    parser.add_argument(
        "--fallback_random_seed",
        default=None,
        help="Random seed for fallback_selection=random; omit for system randomness.",
    )
    parser.add_argument("--data_path", type=Path, default=None, help="Dataset path required by agentic fallback_error")
    parser.add_argument("--work_dir", type=Path, default=None, help="Multi-seed work root required by agentic fallback_error")
    parser.add_argument("--agentic_error_dir", type=Path, default=None, help="Directory for agentic fallback_error artifacts")
    parser.add_argument("--agentic_error_max_turns", type=int, default=20, help="Maximum agentic fallback_error diagnosis turns")
    parser.add_argument("--agentic_error_workers", type=int, default=None, help="Agentic fallback_error workers; defaults to workers")
    parser.add_argument("--agentic_error_verbose", action="store_true", help="Print detailed agentic fallback_error ReAct logs")
    parser.add_argument("--parse_failure_dir", type=Path, default=None, help="Directory for raw parse-failure details")
    args = parser.parse_args()
    args.request_retries = max(1, args.request_retries)
    args.agentic_error_max_turns = max(1, args.agentic_error_max_turns)

    outcome_counts = base.summarize_eval_outcomes(args.eval_dir)
    print(
        "Raw trajectory distribution: "
        f"tasks={outcome_counts['total']}, "
        f"mixed={outcome_counts['mixed']}, "
        f"all_success={outcome_counts['all_success']}, "
        f"all_failure={outcome_counts['all_failure']}"
    )
    if outcome_counts["partial"]:
        print(
            f"Warning: {outcome_counts['partial']} task(s) are missing at least one seed official result.",
            file=sys.stderr,
        )

    pair_random_seed = args.fallback_random_seed or os.getenv("SEED") or "41"
    examples = build_examples(
        args.eval_dir,
        args.logs_dir,
        args.sample,
        args.include_fallback,
        args.pair_strategy,
        args.fallback_selection,
        args.fallback_random_seed,
        pair_random_seed=pair_random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.success_output.parent.mkdir(parents=True, exist_ok=True)
    if not examples:
        args.output.write_text("[]\n", encoding="utf-8")
        args.success_output.write_text("[]\n", encoding="utf-8")
        print(f"No analyzable trajectories; wrote empty records: {args.output}, {args.success_output}")
        return

    mode_counts = {
        "contrastive": sum(1 for example in examples if example["mode"] == "contrastive"),
        "fallback_success": sum(1 for example in examples if example["mode"] == "fallback_success"),
        "fallback_error": sum(1 for example in examples if example["mode"] == "fallback_error"),
    }
    print(
        "Analysis queue: "
        f"CCE_pairs={mode_counts['contrastive']}, "
        f"Trace2Skill_success_fallback={mode_counts['fallback_success']}, "
        f"Trace2Skill_error_fallback={mode_counts['fallback_error']}"
    )

    generation_config = base.parse_generation_config(args.generation_config)
    client = OpenAI(
        api_key=args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        base_url=args.base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"),
    )

    llm_examples = [example for example in examples if example["mode"] != "fallback_error"]
    agentic_error_examples = [example for example in examples if example["mode"] == "fallback_error"]

    error_records: list[dict] = []
    success_records: list[dict] = []
    failures: list[dict] = []
    if llm_examples:
        max_workers = max(1, min(args.workers, len(llm_examples)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(analyze_example, example, args, client, generation_config): example
                for example in llm_examples
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="CCE/Success Analyst", unit="task"):
                example = futures[future]
                try:
                    record = future.result()
                    if record.get("items"):
                        if record["record_source"] == "success":
                            success_records.append(record)
                        else:
                            error_records.append(record)
                    else:
                        failures.append({"example": {"task_id": example["task_id"], "mode": example["mode"]}, "error": "empty items"})
                except Exception as exc:
                    failures.append(
                        {
                            "example": {
                                "task_id": example["task_id"],
                                "mode": example["mode"],
                                "success_seed": example.get("success_seed"),
                                "failure_seed": example.get("failure_seed"),
                            },
                            "error": str(exc),
                        }
                    )

    if agentic_error_examples:
        if args.data_path is None or args.work_dir is None:
            raise ValueError("fallback_error requires --data_path and --work_dir for agentic Trace2Skill Error Analyst")
        instance_index = build_instance_index(str(args.data_path))
        agentic_workers = args.agentic_error_workers
        if agentic_workers is None:
            agentic_workers = min(args.workers, AGENTIC_ERROR_WORKER_CAP)
        agentic_workers = max(1, min(agentic_workers, len(agentic_error_examples)))
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=agentic_workers) as executor:
            futures = {
                executor.submit(analyze_fallback_error_agentic, example, args, instance_index): example
                for example in agentic_error_examples
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Trace2Skill Error Analyst", unit="task"):
                example = futures[future]
                try:
                    record = future.result()
                    if record.get("items"):
                        error_records.append(record)
                    else:
                        failures.append({"example": {"task_id": example["task_id"], "mode": example["mode"]}, "error": "empty items"})
                except Exception as exc:
                    with lock:
                        failures.append(
                            {
                                "example": {
                                    "task_id": example["task_id"],
                                    "mode": example["mode"],
                                    "failure_seed": example.get("failure_seed"),
                                },
                                "error": str(exc),
                            }
                        )

    error_records.sort(
        key=lambda record: (str(record.get("instance_id", "")), str(record.get("source_file", "")))
    )
    success_records.sort(
        key=lambda record: (str(record.get("instance_id", "")), str(record.get("source_file", "")))
    )
    failures.sort(
        key=lambda item: (
            str(item.get("example", {}).get("task_id", "")),
            str(item.get("example", {}).get("mode", "")),
        )
    )

    args.output.write_text(json.dumps(error_records, indent=2, ensure_ascii=False), encoding="utf-8")
    args.success_output.write_text(json.dumps(success_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Error/contrastive records: {len(error_records)} / {len(examples)} -> {args.output}")
    print(f"Success fallback records: {len(success_records)} / {len(examples)} -> {args.success_output}")

    if failures and args.parse_failure_dir:
        args.parse_failure_dir.mkdir(parents=True, exist_ok=True)
        failure_file = args.parse_failure_dir / "cce_failures.json"
        failure_file.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"CCE/Trace2Skill failure records: {len(failures)} -> {failure_file}", file=sys.stderr)


if __name__ == "__main__":
    main()
