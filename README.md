[![Tests](https://github.com/FairRootGroup/powersched/actions/workflows/tests.yml/badge.svg)](https://github.com/FairRootGroup/powersched/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21888087.svg)](https://doi.org/10.5281/zenodo.21888087)

# PowerSched

PowerSched trains a reinforcement-learning agent (PPO) that decides every hour how many nodes of an HPC cluster are powered on, using day-ahead electricity prices. Jobs are dispatched by a conventional scheduler; the agent only controls capacity. It learns to run work in cheap hours, defer it in expensive ones and switch idle nodes off, while keeping waiting times bounded and losing no jobs.

## How it works

- **Simulator** (`src/environment.py`, Gymnasium): a homogeneous cluster of 335 nodes with 96 cores each, 150 W idle and 450 W at full load, one job queue with EASY backfilling, hourly steps in two-week episodes.
- **Workload**: jobs sampled hour by hour from real Slurm traces (`data/`), or from a synthetic generator (`src/workloadgen.py`).
- **Prices**: hourly German day-ahead prices 2022–2025 (`data-external/`).
- **Agent**: observes node states, the next 24 h of prices, summaries of the waiting jobs and the time of day; acts by switching 1–256 nodes on or off.
- **Baselines**: always-on, idle-free (only busy nodes powered) and a rule-based price-threshold controller (`src/heuristics.py`).

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For cluster runs there is an Apptainer recipe in `cluster/powersched-cpu.def`.

## Quick start

Train on two price years and the main trace:

```bash
python train.py --session demo \
    --prices data-external/prices_2023.csv,data-external/prices_2025.csv \
    --hourly-jobs data/allusers-main-30.log --job-arrival-scale 1.5 --iter-limit 10
```

Evaluate the trained model on a held-out year against the baselines:

```bash
python train.py --evaluate-savings --session demo \
    --prices data-external/prices_2024.csv --hourly-jobs data/allusers-main-30.log
```

The full training setup (curriculum, PPO settings, validation) used for the reported runs is in `cluster/run_v2.sh`, e.g. `cluster/run_v2.sh de 1 2024`. `python train.py --help` lists all options.

Run the tests:

```bash
python test/run_all.py
```

## Reproducing the results

`cluster/README.md` describes training on a Slurm cluster, all evaluations (`cluster/eval_final.sh`) and the analysis scripts (`analyze_*.py`) that produce the result tables.

## Repository layout

```
src/         simulator, reward, dispatcher, baselines, prices, workload samplers
train.py     training and evaluation entry point
cluster/     Slurm/Apptainer scripts for training and evaluation
analyze_*.py summaries of training runs and evaluations
test/        tests
data/        anonymised Slurm job traces
data-external/  electricity prices
```

## License

Code: GPL-3.0 (`LICENSE`). Job traces in `data/`: CC BY-NC-ND 4.0. Price data in `data-external/`: CC BY 4.0 (Energy-Charts / SMARD).
