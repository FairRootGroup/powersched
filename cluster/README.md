# cluster/

Training and evaluation scripts for the v2 runs. Each script's header has the full options.

## Runtime

- **`powersched-cpu.def`**: Apptainer recipe for a CPU-only image. It holds Python and the dependencies only. The repository is bind-mounted at run time, so code changes need no rebuild.
  `apptainer build powersched-cpu.sif cluster/powersched-cpu.def`

## Training

- **`run_v2.sh <paper|de|e> <seed> <test-year> [weights]`**: one run. It trains the curriculum (8M steps), validates every 500K steps on the two training years, then evaluates the best validated checkpoint per wait budget and the last checkpoint on the held-out year (seeds 100/200/301, ×1.5 and ×1.0). This built-in evaluation is a quick check after training; the paper's results come from `eval_final.sh` below. Rerunning resumes. It runs in the venv or inside the image; `SMOKE=1` gives a short version.
- **`v2_grid.slurm`**: round 1 as a Slurm array: 3 curricula × 3 seeds × 3 held-out years = 27 runs.
- **`v2_weights.slurm`**: round 2: curriculum `de`, 4 further weight combinations × 3 seeds × 3 years = 36 runs. Round 1's `de` runs supply e4p4s2.

The repository, the trace, the image and the outputs must be on a filesystem the worker nodes see. Submit from the repository root. A run that hits the time limit resumes when its array index is resubmitted.

## Evaluation of finished runs

These run locally, in the venv, with several evaluations in parallel (`PARALLEL`). Results that already exist are skipped, so rerun after an interruption.

- **`eval_year.sh <year|heldout> [sessions dir]`**: evaluates the `de` runs on another price year (e.g. 2022), on rescaled prices (`PRICES`, `TAG`), or on another workload trace (`TRACE`). `STEPS` picks the checkpoints: `best`, `last` or `both`. Results go to `<session>/eval/m<step>_x<scale>_<TAG>.json`.
- **`eval_probe.sh [sessions dir]`**: the observation ablation. It runs each run's selected checkpoint on its held-out year with one part of the observation altered (`analyze_obs_probe.py`). Results go to `<session>/eval/probe/`; summarise them with `analyze_probe.py`.
- **`eval_heuristics.sh "<specs>" [output dir]`**: evaluates the rule-based controllers (`src/heuristics.py`, e.g. `price:quantile=0.25,max_wait=12`) on the price years like the policies. Results go to `sessions/heuristics/test<year>/eval/`; summarise them with `analyze_heuristics.py`.

- **`eval_final.sh <main|trace|probe|heuristics|service|all> [sessions dir]`**: every evaluation behind the paper's results, on the final checkpoints (8M steps) with evaluation seeds 101/201/301, by calling the three scripts above. `service` evaluates the `de` runs on their held-out year at ×1.0, ×1.5 and ×4.0 and records the service accounting (`src/service_accounting.py`: losses by cause, queue capacity, waiting-time percentiles, executed and unfinished work, job classes); summarise with `analyze_service.py`. Results carry the tag prefix `f101_`. The parts write separate files, so they can run on different machines that share the sessions directory.

Summaries of the training runs themselves: `analyze_grid.py` and `analyze_validation.py` in the repository root.

## Reproducing the paper

1. Train: `sbatch cluster/v2_grid.slurm` and `sbatch cluster/v2_weights.slurm` (or `run_v2.sh` per run). The paper uses the `de` runs (main results) and the `e` runs (curriculum comparison).
2. Evaluate: `cluster/eval_final.sh all sessions/v2`.
3. Summarise: `python analyze_final.py --sessions sessions/v2` (results tables and text, per section), `python analyze_probe.py --sessions sessions/v2 --step 8000000 --seeds 101,201,301` (observation ablation) `python analyze_heuristics.py --tag f101` (rule-based controller) and `python analyze_service.py --sessions sessions/v2 --out <dir>` (service tables).

4. Workload sweeps (ten arrival scales per setting, 27 evaluations per weight combination and scale, long: about 1,350 year-long evaluations per setting). For each weight combination, e.g. e2p2s6 (`--efficiency-weight 0.2 --price-weight 0.2 --job-age-weight 0.6`), and each setting:
   ```bash
   W="--session-root sessions/v2 --efficiency-weight 0.2 --price-weight 0.2 --job-age-weight 0.6"
   python run_arrivalscale_grid.py $W --workload jobs23 --out-root analysis/jobs23                 # main trace, held-out years
   python run_arrivalscale_grid.py $W --workload jobs26 --out-root analysis/jobs26                 # second trace, held-out years
   python run_arrivalscale_grid.py $W --workload jobs26 --eval-prices data-external/prices_2022.csv \
       --out-root analysis/jobs26_pr22                                                             # second trace, 2022 prices
   ```
   then the tables and figures per setting: `python analyze_sweep.py --input-dirs analysis/jobs23 --jobs 23 --out sweep_jobs23` (with `--reference-scale 0.6` for the two second-trace settings). `analyze_sweep.py --raw <dir>/multi_run_tables/raw_measurements.csv` redraws them from an archived sweep.

Steps 2 and 3 also work on the archived runs instead of retraining; to summarise the archived controller results, pass their directory: `python analyze_heuristics.py --dir <archive>/heuristics --tag f101`. **`pack_archive.py`** writes that archive: the final checkpoint, validation history, configuration and `f101_` evaluations of every run, the controller evaluations, a manifest with checkpoint hashes, and `archive_README.md` as its README (with the mapping of results to paper sections).
