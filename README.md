# SkillCAT

**Contrastive, Assessment-Augmented and Topology-Aware Skill Self-Evolution for LLM Agents**

Reference implementation accompanying the AAAI 2027 paper *SkillCAT: Contrastive, Assessment-Augmented and Topology-Aware Skill Self-Evolution for LLM Agents*.

SkillCAT turns execution trajectories into a reusable skill document through three observable stages:

| Stage | Name | What it does | Where |
|---|---|---|---|
| 1 | **CCE** — Contrastive Causal Extraction | Samples multiple trajectories per task and contrasts same-task success/failure pairs to localise the causal watershed, then writes candidate skill patches. | `scripts/cce/` |
| 2 | **AAE** — Assessment-Augmented Evolution | Replays each candidate patch on source-task clones, scores the outcome transition, keeps only patches above a threshold, and merges them from low to high score tiers. | `scripts/aae/` |
| 3 | **TTE** — Topology-Aware Task Execution | Compiles the evolved skill into a routable topology of capability nodes and injects only task-relevant nodes at inference time. | `scripts/tte/` |

CCE and AAE run offline during skill learning; TTE runs online during deployment.

> **Scope of this release.** This repository is a **self-contained demo** of the
> three-stage pipeline on the bundled 400-instance `SpreadsheetBench-Verified`
> split (200 tasks for evolution, 200 held-out for testing). It is deliberately
> **not** a full reproduction harness: the full 912-task archive, WikiTQ OOD,
> DocVQA, and the cross-model / cross-family sweeps from the paper are not
> included. `RUN_FULL_DATA` and `RUN_OOD` are off by default for this reason.

---

## Method-to-code map

| Paper | Setting / equation | Implementation |
|---|---|---|
| Sec. 3.2, Eq. (1) | 5 trajectory seeds per evolution task; randomly sampled same-task success/failure pair; single-trajectory fallback for all-success / all-failure tasks | `SAMPLE_SEEDS=41,42,43,44,45`, `--pair_strategy random`, `--include_fallback` in `scripts/cce/run_cce.sh` and `scripts/cce/extract.py` |
| Sec. 3.3, Eq. (2) | Four-tier score: F→S = 3, S→S = 2, F→F = 1, S→F = 0 | `score_source_task()` in `scripts/skillcat_aae_scripts/aae_evolve.py` |
| Sec. 3.3, Eq. (3) | Keep patches with $a_i \ge \theta$, $\theta = 2.0$ | `DEFAULT_MIN_MERGE_SCORE = 2.0` |
| Sec. 3.3, Eq. (4) | Tiered merge from the lowest score tier to the highest | `score_tiered_chunked_merge()` in `scripts/skillcat_aae_scripts/aae_evolve.py` |
| Sec. 3.4, Eqs. (5)–(6) | Graph-based router with `Top-k = 7`; assemble core + selected node bodies | `TTE_TOP_K=7`, `TTE_ROUTER_MODE=llm_graph` in `scripts/tte/run_tte.sh`; routing and assembly in `scripts/tte/routed_eval.py` |
| Sec. 4.1 | 400 verified tasks split 200 / 200; official cell-level evaluator | `TRAIN_START=0`, `TRAIN_END=200`, `EVAL_START=200`, `EVAL_END=400`; `evaluate_with_official.py` |

Two skill initialisations are exercised, matching the paper's *Human-Written*
(`spreadsheet_agent/skills/xlsx`) and *LLM-Gen* (`spreadsheet_agent/skills/xlsx-35B`)
settings. They are run as `deepening` and `creation` respectively.

---

## Repository layout

```text
SkillCAT/
├── experiment/exp_main_1/scripts/run_all_35b.sh   # main demo entry
├── run_spreadsheetbench.py                        # ReAct agent harness / trajectory sampling
├── evaluate_with_official.py                      # official SpreadsheetBench evaluator (incl. --repeat)
├── analyze_results.py                             # per-seed log indexing (incl. --repeat)
├── spreadsheetbench_support.py                   # dataset + workbook helpers
├── scripts/
│   ├── run_skillcat.sh                           # CCE -> AAE -> TTE orchestrator
│   ├── cce/  aae/  tte/  eval/  lib/            # SkillCAT stage implementations
│   ├── skillcat_*_scripts/                      # reusable evolution operators (see Notes)
│   └── skillcat_postprocess_outputs.py          # LibreOffice formula-cache refresh
├── skill_evolver/                                # parallel patch proposal & merge engine
├── spreadsheet_agent/                            # CLI agents, tools, initial skills
├── src/react_agent/                              # LLM client and ReAct loop
├── analysis/                                     # trajectory error analysis
├── gen_config/                                   # decoding configs (2 used by the demo)
├── data/spreadsheetbench_verified/               # 400 tasks (~21 MB, bundled)
└── docs/Supplementary_Material.pdf               # paper supplementary material
```

---

## Setup

**Requirements**

- Linux with Bash (the pipeline uses concurrent `soffice` processes)
- Python 3.10+
- LibreOffice with `soffice` on `PATH` (to refresh formula caches before evaluation)
- An OpenAI-compatible endpoint serving the configured model aliases

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install openai openpyxl tqdm diskcache requests
```

**Model endpoint**

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"
```

The default skill author and skill user are both `Qwen3.5-35B-A3B`. Override
with `AUTHOR_MODEL` and `USER_SPECS="tag:model_name"` when your server exposes
different aliases. Here *author* / *user* denote model roles (the model that
writes the skill vs. the model that executes tasks), not people.

**Data**

The 400 tasks are already bundled at
`data/spreadsheetbench_verified/spreadsheetbench_verified_400/`: a `dataset.json`
index plus one directory per task containing the initial workbook, the gold
workbook, and the instruction. Nothing needs to be downloaded for the demo.

---

## Quick start

Run every command from the repository root.

```bash
# Full demo: CCE -> AAE -> TTE on 200 evolution + 200 held-out tasks,
# for both initialisations (deepening and creation).
bash experiment/exp_main_1/scripts/run_all_35b.sh
```

A fast smoke run that touches only a handful of tasks:

```bash
SMOKE=1 bash experiment/exp_main_1/scripts/run_all_35b.sh
```

The orchestrator runs checkpoint evaluations before CCE, after CCE, after AAE,
and after TTE, so the contribution of each stage is visible in one run.

### Main controls

| Variable | Default | Meaning |
|---|---|---|
| `WORKERS` | `128` | Pipeline concurrency (capped at 128) |
| `SAMPLE_SEEDS` | `41,42,43,44,45` | CCE trajectory seeds (5 by default, as in the paper) |
| `TRAIN_START` / `TRAIN_END` | `0` / `200` | Evolution slice |
| `EVAL_START` / `EVAL_END` | `200` / `400` | Held-out slice |
| `RUN_CCE`, `RUN_AAE`, `RUN_TTE` | `1` | Stage switches (`0`/`1`) |
| `RUN_PRE_CCE_EVAL`, `RUN_POST_CCE_EVAL`, `RUN_POST_AAE_EVAL`, `RUN_POST_TTE_EVAL` | `1` | Checkpoint evaluations |
| `TTE_TOP_K` | `7` | Node budget for the TTE router |
| `TTE_ROUTER_MODE` | `llm_graph` | `llm_graph` (paper default) or `embedding` |
| `CCE_PAIR_STRATEGY` | `random` | `random` (paper), `best_nearmiss`, or `all_mixed` |
| `MISSING_ONLY` | `0` | Reuse completed outputs and rerun only missing workbooks |
| `RESULTS_DIR` | auto | Output root |

All switch variables accept `0` or `1`.

**Optional router.** The paper also studies an embedding-based router. It needs
a local `Qwen3-Embedding-0.6B` checkpoint and is not required for the demo:

```bash
TTE_ROUTER_MODE=embedding \
TTE_EMBEDDING_PROVIDER=local \
TTE_EMBEDDING_MODEL_PATH="/path/to/Qwen3-Embedding-0.6B" \
  bash experiment/exp_main_1/scripts/run_all_35b.sh
```

---

## Outputs

Unless `RESULTS_DIR` is set, results go to
`experiment/exp_main_1/result_author_<author_model>_user_<user_model>/`:

```text
result_author_Qwen3.5-35B-A3B_user_Qwen3.5-35B-A3B/
├── skillcat_deepening/          # Human-Written initialisation
│   ├── checkpoint_eval/         # pre-CCE baseline
│   ├── cce/                     # trajectories, contrastive records, candidate patches
│   ├── aae/                     # replay assessments, evolved skill
│   ├── tte/                     # topology, routed execution, official results
│   └── skillcat_pipeline_summary.json
├── skillcat_creation/           # LLM-Gen initialisation (same layout)
└── main_experiment_1_refine_manifest.json
```

The headline metric is `eval_official_results.json` under
`.../tte/eval/topology_aware_execution/outputs/`, reported as instance accuracy
(a task counts as correct only when all graded cells match the gold workbook).

---

## Supplementary material

The paper's supplementary material is included as
[`docs/Supplementary_Material.pdf`](docs/Supplementary_Material.pdf): prompts,
full experimental settings, additional analyses (efficiency, Codex / Claude Code
applications), ablations, and case studies.

---

## Citation

```bibtex
@inproceedings{chen2027skillcat,
  title     = {SkillCAT: Contrastive, Assessment-Augmented and Topology-Aware
               Skill Self-Evolution for LLM Agents},
  author    = {Chen, Kunfeng and Zhong, Qihuang and Liu, Juhua and Du, Bo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## Notes

- **Reused evolution operators.** `skill_evolver/` and
  `scripts/skillcat_*_scripts/` implement the parallel patch-proposal and merge
  machinery inherited from the Trace2Skill-style pipeline. As stated in the
  paper, AAE reuses this edit procedure and adds source-task replay assessment,
  score-thresholded selection, and tiered merge order on top of it.
- **Initial skills.** `spreadsheet_agent/skills/xlsx/` is derived from the
  official Anthropic `xlsx` skill; its `LICENSE.txt` is kept in place. Please
  respect the terms of the respective upstream materials when reusing them.
- **Demo, not a benchmark harness.** Baselines (Trace2Skill, EvoSkill,
  SkillOpt), the 912-task full set, WikiTQ / DocVQA evaluation, and cross-model
  transfer are outside the scope of this repository.
