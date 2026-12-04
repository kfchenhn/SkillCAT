#!/usr/bin/env python3
"""对比因果提取（CCE）：从同任务成功/失败轨迹对中提取因果性技能记录。"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CCE_PROMPT_VERSION = "cce_en_v2"
MAX_ITEMS_PER_RECORD = 3
RAW_RESPONSE_ERROR_CHARS = 2000


def parse_generation_config(value: str | None) -> dict:
    if not value:
        return {}
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def record_source_for_mode(mode: str) -> str:
    return "success" if mode == "fallback_success" else "error"


def iter_item_candidates(items: object) -> list[dict]:
    if isinstance(items, dict):
        return [items]
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def validate_item_for_mode(item: dict, mode: str) -> dict | None:
    """Keep only item types understood by the downstream combined evolver."""
    normalized = dict(item)
    item_type = str(normalized.get("type", "") or "").strip()
    if mode == "fallback_success":
        if not item_type:
            normalized["type"] = "success_memory"
            return normalized
        if item_type != "success_memory":
            return None
        return normalized

    if item_type not in {"failure_cause", "failure_memory"}:
        normalized["type"] = "failure_cause"
    return normalized


def parse_chat_completion_response(response) -> tuple[str, str]:
    """Extract visible content and optional reasoning from an OpenAI chat response."""
    message = response.choices[0].message
    reply = message.content or ""
    reasoning_content = getattr(message, "reasoning_content", "") or ""
    if "</think>" in reply:
        parts = reply.split("</think>", 1)
        reasoning_content = parts[0].replace("<think>", "").strip()
        reply = parts[1].strip()
    return reply, reasoning_content


def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n\n[...middle of trajectory truncated...]\n\n" + text[-tail:]


def load_eval_results(eval_dir: Path) -> dict[str, dict[str, dict]]:
    """读取 seed_*/eval_official_results.json，返回 task_id -> seed -> result。"""
    by_task: dict[str, dict[str, dict]] = {}
    for seed_dir in sorted(eval_dir.iterdir()):
        if not (seed_dir.is_dir() and seed_dir.name.startswith("seed_")):
            continue
        eval_file = seed_dir / "eval_official_results.json"
        if not eval_file.is_file():
            continue
        payload = json.loads(eval_file.read_text(encoding="utf-8"))
        for result in payload.get("results", []):
            task_id = str(result.get("id", ""))
            if not task_id:
                continue
            by_task.setdefault(task_id, {})[seed_dir.name] = result
    return by_task


def summarize_eval_outcomes(eval_dir: Path) -> dict[str, int]:
    """Summarize raw task-level outcome patterns before CCE filtering."""
    by_task = load_eval_results(eval_dir)
    seed_count = sum(
        1
        for seed_dir in eval_dir.iterdir()
        if seed_dir.is_dir()
        and seed_dir.name.startswith("seed_")
        and (seed_dir / "eval_official_results.json").is_file()
    )
    counts = {
        "total": 0,
        "mixed": 0,
        "all_success": 0,
        "all_failure": 0,
        "partial": 0,
    }
    for seed_results in by_task.values():
        counts["total"] += 1
        if seed_count and len(seed_results) != seed_count:
            counts["partial"] += 1
        successes = sum(1 for result in seed_results.values() if result.get("success") is True)
        failures = sum(1 for result in seed_results.values() if result.get("success") is not True)
        if successes and failures:
            counts["mixed"] += 1
        elif successes:
            counts["all_success"] += 1
        elif failures:
            counts["all_failure"] += 1
    return counts


def result_score(result: dict) -> tuple[float, float, int]:
    """用于从同一任务多条轨迹中挑选最有信息量的一条。"""
    soft = float(result.get("soft_score", 0.0) or 0.0)
    hard = float(result.get("hard_score", 0.0) or 0.0)
    passed_count = int(result.get("passed_count", 0) or 0)
    return (hard, soft, passed_count)


def select_fallback_candidate(
    candidates: list[tuple[str, dict]],
    task_id: str,
    mode: str,
    fallback_selection: str,
    fallback_random_seed: str | None,
) -> tuple[str, dict]:
    """Select one single-trajectory fallback example for all-success/all-failure tasks."""
    if fallback_selection == "best_score":
        return max(candidates, key=lambda item: result_score(item[1]))
    if fallback_random_seed is None:
        return random.SystemRandom().choice(candidates)
    rng = random.Random(f"{fallback_random_seed}:{mode}:{task_id}")
    return rng.choice(candidates)


def find_log(logs_dir: Path, seed_name: str, task_id: str, passed: bool) -> Path | None:
    tag = "SUCCEED" if passed else "FAILED"
    seed_logs = logs_dir / seed_name
    if not seed_logs.is_dir():
        return None
    matches = sorted(
        path for path in seed_logs.iterdir()
        if path.is_file() and path.name.endswith(f"_{task_id}_{tag}.md")
    )
    if matches:
        return matches[0]
    matches = sorted(
        path for path in seed_logs.iterdir()
        if path.is_file() and f"_{task_id}_" in path.name and path.suffix == ".md"
    )
    return matches[0] if matches else None


def build_examples(
    eval_dir: Path,
    logs_dir: Path,
    sample: int | None,
    include_fallback: bool = False,
    pair_strategy: str = "best_nearmiss",
    fallback_selection: str = "random",
    fallback_random_seed: str | None = None,
) -> list[dict]:
    by_task = load_eval_results(eval_dir)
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
            # CCE 核心：每个任务只选一个成功轨迹和一个失败轨迹。
            # 成功轨迹取分数最高者；失败轨迹取“最接近成功”的 near-miss，减少无关噪声。
            if pair_strategy == "all_mixed":
                selected_pairs = [
                    (success_seed, success_result, failure_seed, failure_result)
                    for success_seed, success_result in successes
                    for failure_seed, failure_result in failures
                ]
                selection_reason = "mixed outcomes: all observed success/failure pairs"
            else:
                success_seed, success_result = max(successes, key=lambda item: result_score(item[1]))
                failure_seed, failure_result = max(failures, key=lambda item: result_score(item[1]))
                selected_pairs = [(success_seed, success_result, failure_seed, failure_result)]
                selection_reason = "mixed outcomes: best success vs nearest failed trajectory"

            for success_seed, success_result, failure_seed, failure_result in selected_pairs:
                success_log = find_log(logs_dir, success_seed, task_id, passed=True)
                failure_log = find_log(logs_dir, failure_seed, task_id, passed=False)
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
            # 全成功任务无法构造成败对，随机选一条成功轨迹，退化为 Trace2Skill combined 的 success 证据。
            success_seed, success_result = select_fallback_candidate(
                successes,
                task_id,
                "fallback_success",
                fallback_selection,
                fallback_random_seed,
            )
            success_log = find_log(logs_dir, success_seed, task_id, passed=True)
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
                    "selection_reason": (
                        "all sampled trajectories succeeded: randomly selected one successful "
                        "trajectory for Trace2Skill-style success evidence"
                        if fallback_selection == "random"
                        else "all sampled trajectories succeeded: selected highest-scoring success evidence"
                    ),
                }
            )
            continue

        if failures:
            if not include_fallback:
                continue
            # 全失败任务无法构造成败对，随机选一条失败轨迹，退化为 Trace2Skill combined 的 error 证据。
            failure_seed, failure_result = select_fallback_candidate(
                failures,
                task_id,
                "fallback_error",
                fallback_selection,
                fallback_random_seed,
            )
            failure_log = find_log(logs_dir, failure_seed, task_id, passed=False)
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
                    "selection_reason": (
                        "all sampled trajectories failed: randomly selected one failed trajectory "
                        "for Trace2Skill-style error evidence"
                        if fallback_selection == "random"
                        else "all sampled trajectories failed: selected highest-scoring error evidence"
                    ),
                }
            )

    if missing_logs:
        print(f"Warning: skipped {missing_logs} candidate CCE example(s) because matching logs were not found.", file=sys.stderr)

    return examples[:sample] if sample is not None else examples


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    if "</think>" in stripped:
        stripped = stripped.split("</think>", 1)[1].strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", stripped):
        try:
            parsed, _ = decoder.raw_decode(stripped[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM response does not contain a JSON object")


def prepare_items_for_evolver(items: object, parsed: dict, example: dict) -> list[dict]:
    """把 CCE 顶层因果证据折进 items，避免 combined evolver 归一化时丢失核心信息。"""
    normalized = []
    for item in iter_item_candidates(items):
        valid_item = validate_item_for_mode(item, example["mode"])
        if valid_item is not None:
            normalized.append(valid_item)
    normalized = normalized[:MAX_ITEMS_PER_RECORD]

    if example["mode"] != "contrastive":
        return normalized

    causal = str(parsed.get("causal_watershed", "") or "").strip()
    evidence = str(parsed.get("contrastive_evidence", "") or "").strip()
    if not normalized and (causal or evidence):
        normalized.append(
            {
                "type": "failure_cause",
                "number": 1,
                "title": "CCE Causal Watershed",
                "description": "Causal difference identified from a same-task success/failure trajectory pair",
                "content": "",
                "relation_to_skill": "Translate this causal point into an actionable check or workflow rule for future tasks",
            }
        )
    if not normalized:
        return normalized

    first = dict(normalized[0])
    original_content = str(first.get("content", "") or "").strip()
    evidence_parts = []
    if causal:
        evidence_parts.append(f"CCE causal watershed: {causal}")
    if evidence:
        evidence_parts.append(f"Contrastive evidence: {evidence}")
    if original_content:
        evidence_parts.append(f"Generalizable lesson: {original_content}")
    if evidence_parts:
        first["content"] = "\n".join(evidence_parts)
    if not str(first.get("type", "") or "").strip():
        first["type"] = "failure_cause"
    if not str(first.get("title", "") or "").strip():
        first["title"] = "CCE Causal Watershed"
    if not str(first.get("description", "") or "").strip():
        first["description"] = "Causal difference identified from a same-task success/failure trajectory pair"
    normalized[0] = first
    return normalized


def create_completion_with_retry(
    client: OpenAI,
    args: argparse.Namespace,
    messages: list[dict[str, str]],
    request_kwargs: dict,
):
    for attempt in range(1, args.request_retries + 1):
        try:
            return client.chat.completions.create(
                model=args.model,
                messages=messages,
                **request_kwargs,
            )
        except Exception:
            if attempt >= args.request_retries:
                raise
            time.sleep(min(2 ** attempt, 30))


def build_contrastive_prompt(example: dict, max_log_chars: int) -> list[dict[str, str]]:
    task_id = example["task_id"]
    success_log = truncate_middle(example["success_log"].read_text(encoding="utf-8", errors="replace"), max_log_chars)
    failure_log = truncate_middle(example["failure_log"].read_text(encoding="utf-8", errors="replace"), max_log_chars)
    success_result = json.dumps(example["success_result"], ensure_ascii=False, indent=2)
    failure_result = json.dumps(example["failure_result"], ensure_ascii=False, indent=2)

    system_prompt = """You are the SkillCAT CCE (Contrastive Causal Extraction) analyst.
Compare one successful trajectory and one failed trajectory for the same SpreadsheetBench task.
Your job is to identify the causal watershed: the concrete observation, decision, code choice, or verification step that explains why the success passed and the failure did not.
Do not summarize every difference. Keep only causal, skill-editable lessons that can improve a spreadsheet agent.
Return only valid JSON. Write all JSON string values in English, because the downstream skill-evolution prompts and skill documents are English."""
    user_prompt = f"""Analyze this same-task success/failure trajectory pair.

Task ID: {task_id}
Successful trajectory seed: {example['success_seed']}
Failed trajectory seed: {example['failure_seed']}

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
  "causal_watershed": "1-3 sentences explaining the key decision, observation, code choice, or verification step where success and failure diverged",
  "contrastive_evidence": "Concrete evidence from both trajectories showing why this difference is causal rather than incidental",
  "items": [
    {{
      "type": "failure_cause",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence description of the failure mechanism",
      "content": "Generalizable causal explanation of what went wrong and what should have happened instead",
      "relation_to_skill": "How the current skill should cover this causal point"
    }},
    {{
      "type": "failure_memory",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence lesson to remember for future tasks",
      "content": "Actionable prevention or verification habit",
      "skill_reflection": "Suggested direction for updating the skill document"
    }}
  ]
}}

Constraints:
- Produce at most 3 items.
- Prefer lessons that are supported by a direct success-vs-failure contrast.
- Focus on reusable spreadsheet-agent behavior: inspecting workbook structure, locating answer cells, choosing formulas vs static values, formula construction, date/format handling, recalculation, and data_only verification.
- Ignore incidental environment issues, file paths, API/model behavior, timeouts, and unrelated exploration unless they directly caused an incorrect workbook output.
- Do not invent facts not shown in the trajectories or official results.
- Return JSON only. Do not wrap it in markdown. Do not write Chinese text in JSON values."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_fallback_prompt(example: dict, max_log_chars: int) -> list[dict[str, str]]:
    task_id = example["task_id"]
    mode = example["mode"]
    if mode == "fallback_success":
        log_text = truncate_middle(example["success_log"].read_text(encoding="utf-8", errors="replace"), max_log_chars)
        result_text = json.dumps(example["success_result"], ensure_ascii=False, indent=2)
        system_prompt = """You are the success analyst for the Trace2Skill combined evolution pipeline.
All sampled trajectories for this task succeeded, so a success/failure contrast is not available.
Extract reusable success practices from the randomly selected successful trajectory as success evidence for skill evolution.
Return only valid JSON. Write all JSON string values in English."""
        user_prompt = f"""Task ID: {task_id}
Successful trajectory seed: {example['success_seed']}

Successful official evaluation result:
```json
{result_text}
```

Successful trajectory:
```markdown
{log_text}
```

Return JSON:
{{
  "items": [
    {{
      "type": "success_memory",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence description of the success mechanism",
      "content": "Reusable success strategy or verification habit"
    }}
  ]
}}

Constraints:
- Produce at most 3 items.
- Extract only stable actions, checks, decisions, or verification habits that help future spreadsheet tasks.
- Do not include incidental file paths, environment details, or one-off exploration.
- Return JSON only. Do not wrap it in markdown. Do not write Chinese text in JSON values."""
    else:
        log_text = truncate_middle(example["failure_log"].read_text(encoding="utf-8", errors="replace"), max_log_chars)
        result_text = json.dumps(example["failure_result"], ensure_ascii=False, indent=2)
        system_prompt = """You are the error analyst for the Trace2Skill combined evolution pipeline.
All sampled trajectories for this task failed, so a success/failure contrast is not available.
Extract repairable skill gaps from the randomly selected failed trajectory as error evidence for skill evolution.
Return only valid JSON. Write all JSON string values in English."""
        user_prompt = f"""Task ID: {task_id}
Failed trajectory seed: {example['failure_seed']}

Failed official evaluation result:
```json
{result_text}
```

Failed trajectory:
```markdown
{log_text}
```

Return JSON:
{{
  "items": [
    {{
      "type": "failure_cause",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence description of the failure mechanism",
      "content": "Generalizable explanation of what went wrong and what should have happened instead",
      "relation_to_skill": "How the current skill should cover this failure mechanism"
    }},
    {{
      "type": "failure_memory",
      "number": 1,
      "title": "Short title",
      "description": "One-sentence lesson to remember for future tasks",
      "content": "Actionable prevention or verification habit",
      "skill_reflection": "Suggested direction for updating the skill document"
    }}
  ]
}}

Constraints:
- Produce at most 3 items.
- Focus on repairable spreadsheet-agent skill gaps, not general reasoning complaints.
- Ignore incidental paths, environment details, API/model behavior, timeouts, and one-off exploration.
- Return JSON only. Do not wrap it in markdown. Do not write Chinese text in JSON values."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def analyze_example(example: dict, args: argparse.Namespace, client: OpenAI, generation_config: dict) -> dict:
    if example["mode"] == "contrastive":
        messages = build_contrastive_prompt(example, args.max_log_chars)
    else:
        messages = build_fallback_prompt(example, args.max_log_chars)

    request_kwargs = dict(generation_config)
    request_kwargs.pop("model", None)
    request_kwargs.pop("messages", None)
    response = create_completion_with_retry(client, args, messages, request_kwargs)
    content, _ = parse_chat_completion_response(response)
    try:
        parsed = extract_json_object(content)
    except Exception as exc:
        snippet = content[:RAW_RESPONSE_ERROR_CHARS]
        raise ValueError(f"{exc}; raw_response_prefix={snippet!r}") from exc
    items = prepare_items_for_evolver(parsed.get("items", []), parsed, example)

    source_bits = [example["mode"], example["task_id"]]
    if "success_seed" in example:
        source_bits.append(str(example["success_seed"]))
    if "failure_seed" in example:
        source_bits.append(str(example["failure_seed"]))
    record = {
        "instance_id": example["task_id"],
        "source_file": "_".join(source_bits) + ".json",
        "record_source": record_source_for_mode(example["mode"]),
        "cce_mode": example["mode"],
        "prompt_version": CCE_PROMPT_VERSION,
        "selection_reason": example.get("selection_reason", ""),
        "causal_watershed": parsed.get("causal_watershed", ""),
        "contrastive_evidence": parsed.get("contrastive_evidence", ""),
        "items": items,
    }
    if "success_seed" in example:
        record["success_seed"] = example["success_seed"]
    if "failure_seed" in example:
        record["failure_seed"] = example["failure_seed"]
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillCAT CCE contrastive causal extraction")
    parser.add_argument("--eval_dir", required=True, type=Path, help="包含 seed_*/eval_official_results.json 的目录")
    parser.add_argument("--logs_dir", required=True, type=Path, help="包含 seed_* 轨迹日志目录的根目录")
    parser.add_argument("--output", required=True, type=Path, help="输出 error/CCE records JSON")
    parser.add_argument("--success_output", required=True, type=Path, help="输出 fallback success records JSON")
    parser.add_argument("--model", required=True, help="OpenAI-compatible 模型名")
    parser.add_argument("--base_url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", default=None, help="API key")
    parser.add_argument("--generation_config", default=None, help="JSON 字符串或 JSON 文件路径")
    parser.add_argument("--workers", type=int, default=8, help="CCE 并发请求数")
    parser.add_argument("--request_retries", type=int, default=3, help="单条 CCE 请求失败后的重试次数")
    parser.add_argument("--max_log_chars", type=int, default=24000, help="每条轨迹最多送入模型的字符数")
    parser.add_argument("--sample", type=int, default=None, help="只分析前 N 个对比样本，便于试跑")
    parser.add_argument(
        "--pair_strategy",
        choices=["best_nearmiss", "all_mixed"],
        default="best_nearmiss",
        help="CCE 成败轨迹配对策略。best_nearmiss 每题选 1 对；all_mixed 枚举所有成败组合，成本更高。",
    )
    parser.add_argument(
        "--include_fallback",
        action="store_true",
        help="同时分析全成功/全失败任务的单轨 fallback 证据；默认跳过以保持严格 CCE",
    )
    parser.add_argument(
        "--fallback_selection",
        choices=["random", "best_score"],
        default="random",
        help="全成功/全失败任务的单轨 fallback 选择策略。默认 random，即随机选一个成功或失败样本。",
    )
    parser.add_argument(
        "--fallback_random_seed",
        default=None,
        help="fallback_selection=random 时的随机种子；为空则使用系统随机。",
    )
    parser.add_argument("--parse_failure_dir", type=Path, default=None, help="保存解析失败的原始信息")
    args = parser.parse_args()
    args.request_retries = max(1, args.request_retries)

    outcome_counts = summarize_eval_outcomes(args.eval_dir)
    print(
        "原始轨迹分布："
        f"任务 {outcome_counts['total']}，"
        f"成败混合 {outcome_counts['mixed']}，"
        f"全成功 {outcome_counts['all_success']}，"
        f"全失败 {outcome_counts['all_failure']}"
    )
    if outcome_counts["partial"]:
        print(
            f"Warning: {outcome_counts['partial']} task(s) are missing at least one seed official result.",
            file=sys.stderr,
        )

    examples = build_examples(
        args.eval_dir,
        args.logs_dir,
        args.sample,
        args.include_fallback,
        args.pair_strategy,
        args.fallback_selection,
        args.fallback_random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.success_output.parent.mkdir(parents=True, exist_ok=True)
    if not examples:
        args.output.write_text("[]\n", encoding="utf-8")
        args.success_output.write_text("[]\n", encoding="utf-8")
        print(f"未发现可分析轨迹，已写入空记录：{args.output}, {args.success_output}")
        return
    mode_counts = {
        "contrastive": sum(1 for example in examples if example["mode"] == "contrastive"),
        "fallback_success": sum(1 for example in examples if example["mode"] == "fallback_success"),
        "fallback_error": sum(1 for example in examples if example["mode"] == "fallback_error"),
    }
    print(
        "实际进入分析队列："
        f"CCE 成败对 {mode_counts['contrastive']}，"
        f"全成功退化 {mode_counts['fallback_success']}，"
        f"全失败退化 {mode_counts['fallback_error']}"
    )

    generation_config = parse_generation_config(args.generation_config)
    client = OpenAI(
        api_key=args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        base_url=args.base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"),
    )

    error_records: list[dict] = []
    success_records: list[dict] = []
    failures: list[dict] = []
    max_workers = max(1, min(args.workers, len(examples)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(analyze_example, example, args, client, generation_config): example
            for example in examples
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="CCE/combined 分析", unit="task"):
            example = futures[future]
            try:
                record = future.result()
                if record.get("items"):
                    if example["mode"] == "fallback_success":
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
    print(f"CCE/error 记录：{len(error_records)} / {len(examples)} -> {args.output}")
    print(f"fallback success 记录：{len(success_records)} / {len(examples)} -> {args.success_output}")

    if failures and args.parse_failure_dir:
        args.parse_failure_dir.mkdir(parents=True, exist_ok=True)
        failure_file = args.parse_failure_dir / "cce_failures.json"
        failure_file.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"CCE 失败记录：{len(failures)} -> {failure_file}", file=sys.stderr)


if __name__ == "__main__":
    main()
