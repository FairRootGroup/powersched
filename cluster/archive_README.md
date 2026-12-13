# PowerSched v2: trained runs and evaluation results

Trained policies and evaluation outputs behind the results of the PowerSched paper (v2). Code: <https://github.com/FairRootGroup/powersched>; this archive was written by `cluster/pack_archive.py` of the code release it accompanies.

## Contents

- `manifest.csv`: one row per run: curriculum, reward weights, training seed, held-out price year, training years, the command that trained it, the final checkpoint and its SHA-256.
- `sessions/<run>/`: one directory per run, in the layout `train.py` and the evaluation scripts expect:
  - `models/<weights>/8000000.zip`: the final checkpoint (8M steps). All reported results use it.
  - `models/<weights>/validation.jsonl`: validation during training (every 500K steps, on the two training years), for monitoring only.
  - `config.json`: reward weights, training seed, held-out year and the arguments of every curriculum stage, as recorded. Stages `stageD` and `stageE` (the names in `cluster/run_v2.sh`) are stages 1 and 2 of the paper; the `e` runs have only `stageE`. The recorded trace path `data-internal/allusers-main-30.log` is the non-public original of the released `data/allusers-main-30.log`; both give identical workload distributions and templates.
  - `eval/m8000000_x<scale>_f101_<setting>.json`: evaluations with seeds 101, 201 and 301 over 364 days; `runs` holds one summary per seed.
  - `eval/probe/m8000000_x1.0_<variant>_s<seed>.json`: observation ablation (`de` runs).
- `heuristics/test<year>/eval/*_f101.json`: the rule-based controller on the same price years and seeds.
- `sweeps/<setting>/raw_measurements.csv`: the workload sweeps, one row per evaluation (weight combination, arrival scale, held-out year, training seed, evaluation seed): `jobs23` main trace with held-out prices, `jobs26` second trace with held-out prices, `jobs26_pr22` second trace with 2022 prices. In `jobs26_pr22`, `eval_year` is the run's held-out year, which identifies its training-year pair; the prices are 2022 for all runs.

Runs are named `<curriculum>[_<weights>]_s<seed>_test<year>`. Curriculum `de` (45 runs: five weight combinations × three training seeds × three held-out years) gives the main results; `e` (9 runs, weights e4p4s2) is the curriculum comparison. Weights `e<eff>p<price>s<age>` are the efficiency, price and service-pressure (job-age) weights in tenths; without a tag, e4p4s2.

Evaluation settings (`<setting>`):

| Setting | Prices | Workload trace | Scales |
|---|---|---|---|
| `heldout` | held-out year of the run | main | 1.0, 1.5 |
| `in2023`, `in2024`, `in2025` | a training year of the run | main | 1.0 |
| `new2022` | 2022 | main | 1.0, 1.5 |
| `scaled2022` | 2022 divided by 2.686 | main | 1.5 |
| `trace2611` | held-out year | second (2026-11) | 0.6, 0.9, 1.0, 1.5 |
| `trace2611_new2022` | 2022 | second (2026-11) | 0.6, 0.9, 1.0, 1.5 |
| `service` | held-out year of the run | main | 1.0, 1.5, 4.0 |

The `service` evaluations (`de` runs) also record, for agent and baseline, losses by cause, queue capacity, waiting-time percentiles, executed and unfinished work and outcomes per job class (`service` in each run).

## Results from this archive

With the code release checked out and its Python environment (`requirements.txt`):

```bash
python analyze_final.py --sessions <archive>/sessions        # all result sections, see below
python analyze_probe.py --sessions <archive>/sessions --step 8000000 --seeds 101,201,301
python analyze_heuristics.py --dir <archive>/heuristics --tag f101
python analyze_service.py --sessions <archive>/sessions --out <dir>  # service tables
python analyze_sweep.py --raw <archive>/sweeps/jobs23/raw_measurements.csv --out <dir>  # sweep figures and tables
```

For the two second-trace sweeps, add `--reference-scale 0.6`.

| Paper | Source |
|---|---|
| Results on held-out price years (table) | `analyze_final.py --section main` |
| Comparison with a rule-based controller (table) | `analyze_heuristics.py`, `analyze_final.py --section heuristics` |
| Generalisation across price years (table, 2022, rescaled 2022) | `--section crossyear`, `--section 2022` |
| Generalisation to a second workload trace (table) | `--section trace` |
| Variability across training runs | `--section variability` |
| Curriculum comparison | `--section curricula` |
| Observation ablation (appendix table) | `analyze_probe.py` |
| Service behaviour (results subsection, appendix tables) | `analyze_service.py` |
| Workload sweeps (figures, appendix tables, tail waits) | `analyze_sweep.py` on `sweeps/jobs23`, `jobs26`, `jobs26_pr22` |

## Reproducing the evaluations

Copy or link `sessions/` to the code's `sessions/v2` (or pass the directory), then

```bash
cluster/eval_final.sh all sessions/v2
```

re-runs every evaluation above. Existing results are skipped; to recompute them, first remove `eval/*_f101_*` and `eval/probe/` in every session (`rm -r sessions/v2/*/eval/*_f101_* sessions/v2/*/eval/probe`). The controller is evaluated into the code's `sessions/heuristics/` (summary: `python analyze_heuristics.py --tag f101`); remove `sessions/heuristics/test*/eval/*_f101.json` to recompute it. Evaluation is deterministic given the checkpoint, prices, trace and seed. The archived results were produced with commit 05a7125 of the code, the `service` evaluations with the service accounting added on top of it; the accounting does not change the simulation (the `service` evaluations at ×1.0 and ×1.5 give the same savings as `heldout`), so the code release this archive accompanies reproduces all of them.

The sweeps were run with `run_arrivalscale_grid.py` on the final checkpoints of the `de` runs (ten arrival scales per setting, seeds 101, 201 and 301, 364 days each; commands in `cluster/README.md`). Their per-run output directories are not archived; `raw_measurements.csv` holds every evaluation's totals, and `source_csv` names the run directory each row came from. At scale 1.0 of `jobs23`, the sweep's costs agree with those of the `heldout` evaluations above for every run and seed (the sweep records costs in whole euros).

## Reproducing the training

`cluster/run_v2.sh <curriculum> <seed> <held-out year> <weights>` (the `command` column of `manifest.csv`) trains one run; `cluster/v2_grid.slurm` and `cluster/v2_weights.slurm` submit the grid as Slurm arrays (see `cluster/README.md`). Training uses 8 parallel environments per run. Retrained policies follow the same procedure but are not guaranteed to be bitwise identical to the archived checkpoints.

The training code revision was not recorded (the container had no git). The runs trained between 8 and 12 November 2026; in this period the environment and the PPO setup in the repository did not change, only the bookkeeping of the validation results (`src/validation.py`), which does not affect training.
