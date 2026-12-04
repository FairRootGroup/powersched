"""
Completion metrics: a job counts as completed, and its waiting time enters the completed-job
wait totals, only when it finishes, not when it starts; for the agent and the baseline.

  python -m test.test_job_completion_metrics
"""

import numpy as np

from src.config import CORES_PER_NODE, MAX_JOB_AGE, MAX_NODES
from src.job_management import JobQueue, dispatch_jobs, process_ongoing_jobs
from src.metrics_tracker import MetricsTracker


def _check(is_baseline: bool, wait: int) -> None:
    prefix = "baseline_" if is_baseline else ""
    metrics = MetricsTracker()
    nodes = np.zeros(MAX_NODES, dtype=np.int32)  # all online and idle
    cores_available = np.full(MAX_NODES, CORES_PER_NODE, dtype=np.int32)
    running_jobs: dict[int, dict[str, object]] = {}
    queue = JobQueue(capacity=10)
    queue.add(np.array([1]), np.array([1]), np.array([4]))  # 1 h, 1 node, 4 cores
    for _ in range(wait):
        queue.age(MAX_JOB_AGE)

    launched, next_job_id = dispatch_jobs(queue, nodes, cores_available, running_jobs, next_job_id=0,
                                          metrics=metrics, is_baseline=is_baseline, dispatcher="easy")

    assert launched == 1 and next_job_id == 1 and len(queue) == 0
    assert running_jobs[0]["wait_time"] == wait
    for name in ("jobs_completed", "total_job_wait_time"):
        assert getattr(metrics, prefix + name) == 0
        assert getattr(metrics, "episode_" + prefix + name) == 0

    completed = process_ongoing_jobs(nodes, cores_available, running_jobs, metrics, is_baseline=is_baseline)

    assert completed == [0] and not running_jobs
    assert getattr(metrics, prefix + "jobs_completed") == 1
    assert getattr(metrics, "episode_" + prefix + "jobs_completed") == 1
    assert getattr(metrics, prefix + "total_job_wait_time") == wait
    assert getattr(metrics, "episode_" + prefix + "total_job_wait_time") == wait


def test_agent_completed_jobs_increment_only_when_job_finishes():
    _check(is_baseline=False, wait=3)


def test_baseline_completed_jobs_increment_only_when_job_finishes():
    _check(is_baseline=True, wait=2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
