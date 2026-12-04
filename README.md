# SkillCAT

**Contrastive, Assessment-Augmented and Topology-Aware Skill Self-Evolution for LLM Agents**

Reference implementation for our AAAI 2027 paper. SkillCAT turns agent execution trajectories into a reusable skill document in three stages:

- **CCE** (Contrastive Causal Extraction) — contrast same-task success/failure trajectories and write candidate skill patches.
- **AAE** (Assessment-Augmented Evolution) — replay each patch on its source task, score the outcome transition, keep and merge the useful ones.
- **TTE** (Topology-Aware Task Execution) — compile the skill into a routable topology and inject only task-relevant nodes at inference.

CCE and AAE run offline during skill learning; TTE runs online during deployment.

> This repository is a self-contained **demo** on the bundled 400-instance SpreadsheetBench-Verified split (200 evolution / 200 held-out tasks). It is not a full reproduction: the 912-task set, OOD datasets, baselines and cross-model sweeps are not included.

## Setup

Requires Linux + Bash, Python 3.10+, LibreOffice (`soffice` on `PATH`), and an OpenAI-compatible endpoint.

```bash
python -m pip install openai openpyxl tqdm diskcache requests

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"
```

The default skill author and skill user are both `Qwen3.5-35B-A3B`; override with `AUTHOR_MODEL` and `USER_SPECS="tag:model_name"`. The 400 tasks are bundled in `data/spreadsheetbench_verified/spreadsheetbench_verified_400/` — nothing to download.

## Quick start

From the repository root:

```bash
bash experiment/exp_main_1/scripts/run_all_35b.sh
```

This runs CCE → AAE → TTE with a checkpoint evaluation before and after each stage, for both skill initialisations. For a tiny smoke run, use `SMOKE=1 bash experiment/exp_main_1/scripts/run_all_35b.sh`.

Common switches: `WORKERS` (default 128), `SAMPLE_SEEDS` (5 seeds), `RUN_CCE` / `RUN_AAE` / `RUN_TTE`, `TTE_TOP_K` (7), `CCE_PAIR_STRATEGY` (random), `RESULTS_DIR`. `RUN_FULL_DATA` and `RUN_OOD` are off by default.

Results go to `experiment/exp_main_1/result_author_*_user_*/`; the headline metric is `eval_official_results.json` under each `tte/eval/topology_aware_execution/outputs/`.

## Layout

| Path | Contents |
|---|---|
| `experiment/exp_main_1/scripts/run_all_35b.sh` | main demo entry |
| `scripts/` | CCE / AAE / TTE implementations and orchestrator |
| `skill_evolver/` | patch proposal and merge engine |
| `spreadsheet_agent/`, `src/react_agent/` | agent harness, tools, initial skills |
| `run_spreadsheetbench.py`, `evaluate_with_official.py` | trajectory sampling and official evaluator |
| `data/` | bundled 400 tasks |
| `docs/Supplementary_Material.pdf` | paper supplementary material |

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

*Note:* `spreadsheet_agent/skills/xlsx/` is derived from the upstream Anthropic `xlsx` skill and keeps its own `LICENSE.txt`; please respect the respective upstream terms when reusing these materials.
