# SkillCAT

**Contrastive, Assessment-Augmented and Topology-Aware Skill Self-Evolution for LLM Agents**

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2606.13317-b31b1b.svg)](https://arxiv.org/abs/2606.13317) [![Supplementary Material](https://img.shields.io/badge/Supplementary%20Material-PDF-blue.svg)](docs/Supplementary_Material.pdf)

📄 **Paper:** [arXiv:2606.13317](https://arxiv.org/abs/2606.13317) · 📎 **Supplementary Material:** [docs/Supplementary_Material.pdf](docs/Supplementary_Material.pdf)

Reference implementation for our AAAI 2027 paper. SkillCAT turns agent execution trajectories into a reusable skill document in three stages:

- **CCE** (Contrastive Causal Extraction) — contrast same-task success/failure trajectories and write candidate skill patches.
- **AAE** (Assessment-Augmented Evolution) — replay each patch on its source task, score the outcome transition, keep and merge the useful ones.
- **TTE** (Topology-Aware Task Execution) — compile the skill into a routable topology and inject only task-relevant nodes at inference.

CCE and AAE run offline during skill learning; TTE runs online during deployment.

> This repository is a **demo** on the bundled 400-instance SpreadsheetBench-Verified split (200 evolution / 200 held-out tasks).

## ⚙️ Setup

Requires Linux + Bash, Python 3.10+, LibreOffice (`soffice` on `PATH`), and an OpenAI-compatible endpoint.

```bash
python -m pip install openai openpyxl tqdm diskcache requests

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"
```

The default skill author and skill user are both `Qwen3.5-35B-A3B`; override with `AUTHOR_MODEL` and `USER_SPECS="tag:model_name"`. The 400 tasks are bundled in `data/spreadsheetbench_verified/spreadsheetbench_verified_400/` — nothing to download.

## 🚀 Quick start

From the repository root:

```bash
bash experiment/exp_main_1/scripts/run_all_35b.sh
```

This runs CCE → AAE → TTE with a checkpoint evaluation before and after each stage, for both skill initialisations.

Results go to `experiment/exp_main_1/result_author_*_user_*/`; the headline metric is `eval_official_results.json` under each `tte/eval/topology_aware_execution/outputs/`.

## ✒️ Citation

```bibtex
@article{chen2026skillcat,
  title={SkillCAT: Contrastive, assessment-augmented and topology-aware skill self-evolution for LLM agents},
  author={Chen, Kunfeng and Zhong, Qihuang and Liu, Juhua and Du, Bo},
  journal={arXiv preprint arXiv:2606.13317},
  year={2026}
}
```

*Note:* `spreadsheet_agent/skills/xlsx/` is derived from the upstream Anthropic `xlsx` skill and keeps its own `LICENSE.txt`; please respect the respective upstream terms when reusing these materials.
