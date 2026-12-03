"""
Service accounting of an evaluation: what happens to every job and to its work, per job class.

One ServiceLedger per side (agent, baseline) follows the jobs over the whole continuous evaluation:
arrivals, queue-full rejections, age expiry, launches with their waiting time, completions, flushes
(training only), and the work executed every hour. summary() adds the jobs still queued or running
at the end and checks that nothing is lost on the way:

  jobs:       arrived = completed + expired + rejected + flushed + queued + running at the end
  core-hours: arrived = executed + expired + rejected + flushed + queued + remaining running work

A job's work is nodes x cores per node x runtime (core-hours, as requested). The end point is after
the last hour's dispatch and execution, before the next hour's completions: a running job then has
max(runtime left - 1, 0) hours to go, and one with 1 hour left has executed all its work.

Job classes (inclusive ranges, upper bounds of the last class open):
  nodes      1 | 2-4 | 5-8 | 9+
  cores      0-1 | 2-8 | 9-32 | 33-96 | 97-384 | 385+   (total over all nodes; 0 = zero-core packets)
  runtime h  1 | 2-6 | 7-24 | 25-72 | 73+
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Any

import numpy as np

from src.config import MAX_JOB_AGE

NODE_EDGES: tuple[int, ...] = (2, 5, 9)
CORE_EDGES: tuple[int, ...] = (2, 9, 33, 97, 385)
DURATION_EDGES: tuple[int, ...] = (2, 7, 25, 73)
N_NODE, N_CORE, N_DURATION = len(NODE_EDGES) + 1, len(CORE_EDGES) + 1, len(DURATION_EDGES) + 1
N_CLASSES = N_NODE * N_CORE * N_DURATION
OUTCOMES: tuple[str, ...] = ("arrived", "launched", "completed", "expired", "rejected", "flushed")


def class_labels() -> dict[str, list[str]]:
    """Labels of the node, core and runtime classes, in index order."""
    def labels(edges: tuple[int, ...], first: int) -> list[str]:
        bounds = [first, *edges]
        out = [f"{lo}-{hi - 1}" if hi - 1 > lo else f"{lo}" for lo, hi in zip(bounds, edges)]
        return out + [f"{edges[-1]}+"]
    return {"nodes": labels(NODE_EDGES, 1), "cores": labels(CORE_EDGES, 0), "runtime_h": labels(DURATION_EDGES, 1)}


def job_classes(durations: np.ndarray, nodes: np.ndarray, cores_per_node: np.ndarray) -> np.ndarray:
    """Class index (node class, core class, runtime class flattened) of each job."""
    nodes = np.asarray(nodes, dtype=np.int64)
    node_c = np.searchsorted(NODE_EDGES, nodes, side="right")
    core_c = np.searchsorted(CORE_EDGES, nodes * np.asarray(cores_per_node, dtype=np.int64), side="right")
    dur_c = np.searchsorted(DURATION_EDGES, np.asarray(durations, dtype=np.int64), side="right")
    return (node_c * N_CORE + core_c) * N_DURATION + dur_c


def job_class(duration: int, nodes: int, cores_per_node: int) -> int:
    """job_classes() for one job, without numpy overhead (used for every launched job)."""
    return ((bisect_right(NODE_EDGES, nodes) * N_CORE + bisect_right(CORE_EDGES, nodes * cores_per_node))
            * N_DURATION + bisect_right(DURATION_EDGES, duration))


def _work(durations: np.ndarray, nodes: np.ndarray, cores_per_node: np.ndarray) -> np.ndarray:
    return np.asarray(durations, dtype=np.int64) * np.asarray(nodes, dtype=np.int64) * np.asarray(cores_per_node, dtype=np.int64)


def hist_percentile(hist: np.ndarray, q: float) -> int | None:
    """Nearest-rank percentile (hours) of a waiting-time histogram, None if it is empty."""
    cumulative = np.cumsum(np.asarray(hist, dtype=np.int64))
    if cumulative[-1] == 0:
        return None
    rank = int(np.ceil(q / 100.0 * cumulative[-1]))
    return int(np.searchsorted(cumulative, max(rank, 1), side="left"))


def _trim(hist: np.ndarray) -> list[int]:
    """Histogram as a list without trailing zeros (index = waiting hours)."""
    nonzero = np.flatnonzero(hist)
    return hist[:nonzero[-1] + 1].tolist() if len(nonzero) else []


class ServiceLedger:
    """Job and work accounting of one side (agent or baseline) over a continuous evaluation."""

    def __init__(self, queue_capacity: int) -> None:
        self.queue_capacity = queue_capacity
        self.jobs = {o: np.zeros(N_CLASSES, dtype=np.int64) for o in OUTCOMES}
        self.work = {o: np.zeros(N_CLASSES, dtype=np.int64) for o in OUTCOMES}
        # Waiting time at launch per class, hours 0..MAX_JOB_AGE (older jobs have expired).
        self.wait_hist = np.zeros((N_CLASSES, MAX_JOB_AGE + 1), dtype=np.int64)
        # Flushed running jobs: their number and the part of their work that had already executed.
        self.flushed_running = 0
        self.flushed_running_executed = 0
        self.executed = 0
        self.hours = 0
        self.max_queue_before_dispatch = 0
        self.hours_at_capacity = 0
        self.hours_with_rejection = 0
        self.hours_with_expiry = 0

    def _add(self, outcome: str, durations, nodes, cores_per_node) -> None:
        if len(durations) == 0:
            return
        classes = job_classes(durations, nodes, cores_per_node)
        self.jobs[outcome] += np.bincount(classes, minlength=N_CLASSES)
        self.work[outcome] += np.bincount(classes, weights=_work(durations, nodes, cores_per_node),
                                          minlength=N_CLASSES).astype(np.int64)

    def arrive(self, durations, nodes, cores_per_node, admitted: int) -> None:
        """New arrivals; the queue admitted the first ``admitted`` of them and rejected the rest."""
        self._add("arrived", durations, nodes, cores_per_node)
        if admitted < len(durations):
            self._add("rejected", durations[admitted:], nodes[admitted:], cores_per_node[admitted:])
            self.hours_with_rejection += 1

    def expire(self, rows: np.ndarray) -> None:
        """Queue rows [duration, age, nodes, cores per node] removed by age expiry."""
        if len(rows):
            self._add("expired", rows[:, 0], rows[:, 2], rows[:, 3])
            self.hours_with_expiry += 1

    def before_dispatch(self, queue_length: int) -> None:
        """Queue length after expiry and admission, before dispatch (once per hour)."""
        self.hours += 1
        self.max_queue_before_dispatch = max(self.max_queue_before_dispatch, queue_length)
        if queue_length >= self.queue_capacity:
            self.hours_at_capacity += 1

    def launch(self, rows: np.ndarray) -> None:
        """Queue rows of the jobs started in one dispatch; their age is the waiting time."""
        if len(rows) == 0:
            return
        durations, waits, nodes, cores = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        classes = job_classes(durations, nodes, cores)
        self.jobs["launched"] += np.bincount(classes, minlength=N_CLASSES)
        self.work["launched"] += np.bincount(classes, weights=_work(durations, nodes, cores),
                                             minlength=N_CLASSES).astype(np.int64)
        np.add.at(self.wait_hist, (classes, np.minimum(waits, MAX_JOB_AGE)), 1)

    def complete(self, classes: list[int], work: list[int]) -> None:
        if classes:
            np.add.at(self.jobs["completed"], classes, 1)
            np.add.at(self.work["completed"], classes, work)

    def execute(self, used_cores: int) -> None:
        """Cores busy during this hour."""
        self.executed += int(used_cores)

    def flush(self, queue_rows: np.ndarray, running_jobs: dict[int, dict[str, Any]]) -> None:
        """Waiting and running jobs dropped by the training-only flush."""
        self._add("flushed", queue_rows[:, 0], queue_rows[:, 2], queue_rows[:, 3])
        for job in running_jobs.values():
            self.jobs["flushed"][job["class"]] += 1
            self.work["flushed"][job["class"]] += job["work"]
            self.flushed_running += 1
            self.flushed_running_executed += job["work"] - _remaining(job)

    def summary(self, queue_rows: np.ndarray, running_jobs: dict[int, dict[str, Any]]) -> dict:
        """Totals, waiting-time statistics, end state, balance checks and per-class views."""
        end_jobs = {"queued": np.zeros(N_CLASSES, dtype=np.int64), "running": np.zeros(N_CLASSES, dtype=np.int64)}
        end_work = {k: np.zeros(N_CLASSES, dtype=np.int64) for k in ("queued", "running", "running_remaining")}
        if len(queue_rows):
            classes = job_classes(queue_rows[:, 0], queue_rows[:, 2], queue_rows[:, 3])
            end_jobs["queued"] += np.bincount(classes, minlength=N_CLASSES)
            end_work["queued"] += np.bincount(classes, weights=_work(queue_rows[:, 0], queue_rows[:, 2], queue_rows[:, 3]),
                                              minlength=N_CLASSES).astype(np.int64)
        fully_executed = 0
        for job in running_jobs.values():
            c = job["class"]
            end_jobs["running"][c] += 1
            end_work["running"][c] += job["work"]
            end_work["running_remaining"][c] += _remaining(job)
            fully_executed += int(job["duration"]) <= 1

        jobs = {o: int(v.sum()) for o, v in self.jobs.items()}
        work = {o: int(v.sum()) for o, v in self.work.items()}
        lost = jobs["expired"] + jobs["rejected"] + jobs["flushed"]
        # Lost work: all of expired, rejected and flushed waiting jobs, the unexecuted part of flushed running ones.
        lost_work = work["expired"] + work["rejected"] + work["flushed"] - self.flushed_running_executed
        hist = self.wait_hist.sum(axis=0)
        launched = int(hist.sum())
        out: dict[str, Any] = {
            "jobs": {**jobs, "lost": lost, "end_queued": int(end_jobs["queued"].sum()),
                     "end_running": int(end_jobs["running"].sum()), "end_running_fully_executed": fully_executed},
            "core_hours": {**work, "executed": self.executed, "end_queued": int(end_work["queued"].sum()),
                           "end_running": int(end_work["running"].sum()),
                           "end_running_remaining": int(end_work["running_remaining"].sum())},
            "queue": {"capacity": self.queue_capacity, "hours": self.hours,
                      "max_before_dispatch": self.max_queue_before_dispatch,
                      "hours_at_capacity": self.hours_at_capacity, "hours_with_rejection": self.hours_with_rejection,
                      "hours_with_expiry": self.hours_with_expiry},
            "wait_h": {"mean": float(hist @ np.arange(len(hist)) / launched) if launched else None,
                       **{f"p{q}": hist_percentile(hist, q) for q in (50, 95, 99)},
                       "max": int(np.flatnonzero(hist)[-1]) if launched else None, "hist": _trim(hist)},
            "checks": {  # all zero if every job and every core-hour is accounted for
                "jobs": jobs["arrived"] - jobs["completed"] - lost - int(end_jobs["queued"].sum())
                        - int(end_jobs["running"].sum()),
                "core_hours": work["arrived"] - self.executed - lost_work - int(end_work["queued"].sum())
                              - int(end_work["running_remaining"].sum()),
                "launched": jobs["launched"] - jobs["completed"] - self.flushed_running - int(end_jobs["running"].sum()),
                "wait_hist": launched - jobs["launched"],
            },
        }
        out["classes"] = self._class_views(end_jobs, end_work)
        return out

    def _class_views(self, end_jobs: dict[str, np.ndarray], end_work: dict[str, np.ndarray]) -> dict:
        """Outcomes and waiting times by node class, by core class and by runtime class (marginal views)."""
        shape = (N_NODE, N_CORE, N_DURATION)
        views = {}
        for axis, (name, labels) in enumerate(class_labels().items()):
            other = tuple(a for a in range(3) if a != axis)
            def marginal(v: np.ndarray) -> np.ndarray:
                return v.reshape(shape).sum(axis=other)
            hist = self.wait_hist.reshape(*shape, -1).sum(axis=other)
            rows = []
            for i, label in enumerate(labels):
                row = {"class": label}
                for o in OUTCOMES:
                    row[f"{o}_jobs"] = int(marginal(self.jobs[o])[i])
                    row[f"{o}_core_hours"] = int(marginal(self.work[o])[i])
                for k in ("queued", "running"):
                    row[f"end_{k}_jobs"] = int(marginal(end_jobs[k])[i])
                for k in ("queued", "running", "running_remaining"):
                    row[f"end_{k}_core_hours"] = int(marginal(end_work[k])[i])
                row["wait_hist"] = _trim(hist[i])
                rows.append(row)
            views[name] = rows
        return views


def _remaining(job: dict[str, Any]) -> int:
    """Work a running job still has to execute after this hour (see the module docstring)."""
    cores = sum(c for _, c in job["allocation"])
    return cores * max(int(job["duration"]) - 1, 0)
