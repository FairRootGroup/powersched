# Oracle references (`src/oracle.py`)

Two perfect-foresight references for the electricity cost of an episode's workload. They put the
agent's savings into context; neither is a bound on what an online controller can achieve. Enable
them with `train.py --oracle`.

Both see, for each 336 h episode, all prices and all arriving jobs in advance, plus the jobs
waiting in the agent's queue at the start of the episode. Both charge each used core-hour at
full-load power (450 W / 96 cores) without idle-node overhead, so under negative prices their cost
can be negative. Both share the interface `reset()` / `record()` / `solve()`.

## ContiguousOracle (the paper's "oracle")

A relaxed perfect-foresight reference that keeps the job structure:

- a job cannot start before it arrives and must start within `MAX_JOB_AGE` (336 h) of arrival;
- it runs in one contiguous window for its full duration;
- the cores in use never exceed the cluster's aggregate capacity (335 × 96), but per-node
  placement is not checked.

The schedule is computed greedily, least slack first: jobs with the fewest feasible start times
relative to their duration are placed first, each in the cheapest window that still fits (window
prices via prefix sums). The result is feasible for the relaxed problem but not necessarily
optimal, so its cost is neither a lower bound for the relaxed problem nor for any controller.

Jobs that cannot be placed contribute no cost. They are counted separately: `spillover_count`
for jobs that cannot finish before the episode ends, `unscheduled_count` for jobs whose waiting
limit leaves no window or that are blocked by capacity.

## LiquidOracle

Treats the episode's work as a divisible pool of core-hours, ignoring arrival times, deadlines
and job boundaries, and fills the cheapest hours first up to cluster capacity. It is the
optimum of that fluid relaxation and a quick, very optimistic sanity check (the model of
Aikema et al. is of this kind).

## Reported quantities

Per evaluation (`eval_summary.json`, and the sweep CSVs via `src/evaluation_csv.py`):

- `oracle_contiguous_eur`, `oracle_liquid_eur`: costs of the two references;
- `oracle_capture_pct` = (idle-free baseline cost − agent cost) / (idle-free baseline cost −
  contiguous oracle cost) × 100, the share of the reference's headroom the agent captures.

Headroom and capture are diagnostics for comparing settings, not absolute measures of optimality.
