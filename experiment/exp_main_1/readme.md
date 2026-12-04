# Main Demo: CCE -> AAE -> TTE on the 400-Instance Split

This is the entry point for the public demo. It runs the three SkillCAT stages
on the bundled SpreadsheetBench-Verified 400-instance split (200 evolution
tasks, 200 held-out tasks):

```text
CCE: multi-seed same-task trajectories -> contrastive causal evidence
     (plus all-success / all-failure single-trajectory fallback) -> candidate patches
AAE: source-task replay assessment -> score-thresholded, tiered merge -> final skill
TTE: topology compilation -> per-task LLM graph routing -> compact skill -> official eval
```

Run from the repository root:

```bash
bash experiment/exp_main_1/scripts/run_all_35b.sh
```

Fast smoke run (5 evolution tasks, 5 held-out tasks):

```bash
SMOKE=1 bash experiment/exp_main_1/scripts/run_all_35b.sh
```

`RUN_FULL_DATA` and `RUN_OOD` default to `0` because the public release bundles
only the 400-instance verified split. They are optional hooks for the full
912-task SpreadsheetBench archive and WikiTableQuestions OOD data; enable them
only after pointing `FULL_DATA_PATH` / `OOD_DATA_PATH` at your own copies.

Results are written under
`experiment/exp_main_1/result_author_<author_model>_user_<user_model>/`.
