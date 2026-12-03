"""
Service accounting (src/service_accounting.py): every job and every core-hour is accounted for,
on both sides, and the ledger agrees with the existing counters.

  python -m test.test_service_accounting
"""

import numpy as np

from src.environment import ComputeClusterEnv
from src.job_management import JobQueue
from src.plot_config import PlotConfig
from src.service_accounting import (
    N_CLASSES, ServiceLedger, class_labels, hist_percentile, job_class, job_classes,
)
from src.weights import Weights
from src.workloadgen import WorkloadGenConfig, WorkloadGenerator


def _make_env(flush_after_drop_streak=0):
    workload = WorkloadGenerator(WorkloadGenConfig(arrivals="poisson", poisson_lambda=300.0,
                                                   poisson_lambda_duration=10.0, poisson_lambda_nodes=3.0,
                                                   poisson_lambda_cores=24.0))
    return ComputeClusterEnv(weights=Weights(0.4, 0.4, 0.0, 0.2, 0.0), session="test_service_accounting",
                             render_mode="none", external_prices=None, external_durations=None,
                             external_jobs=None, external_hourly_jobs=None, plot_config=PlotConfig(),
                             steps_per_iteration=10**9, evaluation_mode=True, workload_gen=workload,
                             output_dir="test/test_output", flush_after_drop_streak=flush_after_drop_streak,
                             service_accounting=True)


def _run(env, actions):
    env.reset(seed=7)
    for action in actions:
        _obs, _r, terminated, truncated, _ = env.step(np.array(action))
        if terminated or truncated:
            env.reset()


def _summaries(env):
    m = env.metrics
    return (m.service[0].summary(env.queue.rows(), env.running_jobs),
            m.service[1].summary(env.baseline_queue.rows(), env.baseline_running_jobs))


def _assert_balanced(summary):
    assert all(v == 0 for v in summary["checks"].values()), summary["checks"]
    for name, rows in summary["classes"].items():
        for key in ("arrived_jobs", "completed_jobs", "rejected_jobs", "end_queued_jobs", "end_running_core_hours"):
            total_key = key.removesuffix("_jobs").removesuffix("_core_hours")
            section = "jobs" if key.endswith("_jobs") else "core_hours"
            assert sum(r[key] for r in rows) == summary[section][total_key], (name, key)


def test_classes():
    assert class_labels() == {"nodes": ["1", "2-4", "5-8", "9+"],
                              "cores": ["0-1", "2-8", "9-32", "33-96", "97-384", "385+"],
                              "runtime_h": ["1", "2-6", "7-24", "25-72", "73+"]}
    rng = np.random.default_rng(0)
    d, n, c = rng.integers(1, 171, 500), rng.integers(1, 17, 500), rng.integers(0, 97, 500)
    vectorized = job_classes(d, n, c)
    assert all(job_class(int(a), int(b), int(e)) == v for a, b, e, v in zip(d, n, c, vectorized))
    assert vectorized.min() >= 0 and vectorized.max() < N_CLASSES


def test_percentile():
    hist = np.zeros(10, dtype=np.int64)
    hist[[0, 3, 9]] = [90, 9, 1]  # 100 jobs
    assert hist_percentile(hist, 50) == 0 and hist_percentile(hist, 90) == 0
    assert hist_percentile(hist, 95) == 3 and hist_percentile(hist, 99) == 3 and hist_percentile(hist, 100) == 9
    assert hist_percentile(np.zeros(5), 95) is None


def test_queue_records_expired_rows():
    q = JobQueue(capacity=10)
    q.add(np.array([1, 2, 3]), np.array([1, 1, 2]), np.array([4, 5, 6]))
    for _ in range(3):
        assert q.age(3) == 0 and len(q.expired_rows) == 0
    assert q.age(3) == 3
    assert q.expired_rows[:, 0].tolist() == [1, 2, 3] and q.expired_rows[:, 2].tolist() == [1, 1, 2]


def test_ledger_by_hand():
    ledger = ServiceLedger(queue_capacity=2)
    durations, nodes, cores = np.array([1, 3, 2]), np.array([1, 2, 1]), np.array([4, 10, 96])
    ledger.arrive(durations, nodes, cores, admitted=2)
    ledger.before_dispatch(2)
    s = ledger.summary(np.empty((0, 4), dtype=np.int32), {})
    assert s["jobs"]["arrived"] == 3 and s["jobs"]["rejected"] == 1
    assert s["core_hours"]["arrived"] == 4 + 60 + 192 and s["core_hours"]["rejected"] == 192
    assert s["queue"]["hours_at_capacity"] == 1 and s["queue"]["hours_with_rejection"] == 1


def test_balances_normal_load():
    """Mixed actions without losses: all checks zero, agrees with the existing counters."""
    env = _make_env()
    rng = np.random.default_rng(1)
    _run(env, [(int(rng.integers(0, 3)), int(rng.integers(0, 9))) for _ in range(700)])
    agent, baseline = _summaries(env)
    for s in (agent, baseline):
        _assert_balanced(s)
    m = env.metrics
    assert agent["jobs"]["arrived"] == m.jobs_submitted and baseline["jobs"]["arrived"] == m.baseline_jobs_submitted
    assert agent["jobs"]["completed"] == m.jobs_completed and baseline["jobs"]["completed"] == m.baseline_jobs_completed
    assert agent["jobs"]["launched"] == m.jobs_launched and baseline["jobs"]["launched"] == m.baseline_jobs_launched
    assert agent["jobs"]["rejected"] == m.jobs_rejected_queue_full
    assert agent["jobs"]["expired"] + agent["jobs"]["rejected"] == m.jobs_dropped
    assert agent["queue"]["hours"] == 700
    assert agent["wait_h"]["mean"] == m.total_job_wait_time_launch / m.jobs_launched
    assert agent["queue"]["max_before_dispatch"] >= m.max_queue_size_reached


def test_balances_with_losses():
    """All nodes off for a long time: expiry and rejection on the agent side, still balanced."""
    env = _make_env()
    _run(env, [(0, 8)] * 450 + [(2, 8)] * 50)
    agent, baseline = _summaries(env)
    assert agent["jobs"]["expired"] > 0 and agent["jobs"]["rejected"] > 0
    assert agent["queue"]["hours_at_capacity"] > 0 and agent["queue"]["hours_with_expiry"] > 0
    for s in (agent, baseline):
        _assert_balanced(s)
    assert agent["jobs"]["expired"] + agent["jobs"]["rejected"] == env.metrics.jobs_dropped


def test_balances_with_flush():
    """The training-only flush drops waiting and running jobs; their work is still accounted for."""
    env = _make_env(flush_after_drop_streak=3)
    _run(env, [(1, 0)] * 30 + [(0, 8)] * 420 + [(2, 8)] * 30)
    agent, baseline = _summaries(env)
    assert agent["jobs"]["flushed"] > 0
    for s in (agent, baseline):
        _assert_balanced(s)
    assert agent["jobs"]["flushed"] == env.metrics.jobs_flushed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
