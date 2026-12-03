import time
from typing import Any

from gymnasium import spaces
import gymnasium as gym
import numpy as np
from colorama import init, Fore

from src.prices import Prices
from src.weights import Weights
from src.plot_config import PlotConfig
from src.plotter import plot_episode
from src.sampler_duration import durations_sampler
from src.sampler_jobs import DurationSampler
from src.sampler_hourly import hourly_sampler
from src.workloadgen import WorkloadGenerator

# Import refactored modules
from src.config import (
    MAX_NODES, NODE_CHANGE_STEPS, MAX_JOB_DURATION, MAX_JOB_AGE, MAX_QUEUE_SIZE,
    CORES_PER_NODE, MAX_NODES_PER_JOB, EPISODE_HOURS, QUEUE_AGE_BIN_EDGES, QUEUE_SIZE_BIN_EDGES
)
from src.job_management import process_ongoing_jobs, dispatch_jobs, JobQueue, DISPATCHERS
from src.node_management import adjust_nodes
from src.reward_calculation import RewardCalculator, power_consumption_mwh
from src.baseline import baseline_step
from src.workload_generator import generate_jobs
from src.metrics_tracker import MetricsTracker
from src.service_accounting import ServiceLedger
from src.oracle import LiquidOracle, ContiguousOracle


init()  # Initialize colorama

# Observation scaling (see ComputeClusterEnv._observation)
PRICE_SCALE = 100.0  # EUR/MWh per observation unit
PRICE_OBS_LIMIT = 10.0  # prices beyond +-1000 EUR/MWh are clipped in the observation
_LOG_MAX_COUNT = float(np.log1p(MAX_QUEUE_SIZE))
_LOG_MAX_CORE_HOURS = float(np.log1p(MAX_QUEUE_SIZE * MAX_JOB_DURATION * MAX_NODES_PER_JOB * CORES_PER_NODE))


class PlottingComplete(Exception):
    """Raised when plotting is complete and the application should terminate."""
    pass


class ComputeClusterEnv(gym.Env):
    """An environment for scheduling compute jobs based on electricity price predictions."""

    metadata = {'render.modes': ['human', 'none']}
    DROP_STREAK_TERMINATION_PENALTY = -200.0

    def render(self, mode: str = 'human') -> None:
        self.render_mode = mode

    def set_progress(self, iterations: int) -> None:
        self.current_step = iterations * self.steps_per_iteration
        self.current_episode = self.current_step // EPISODE_HOURS
        print(f"Resuming training... step: {self.current_step}, episode: {self.current_episode}, hour: {self.metrics.current_hour}")
        self.next_plot_save = iterations * self.steps_per_iteration + EPISODE_HOURS

    def env_print(self, *args: Any) -> None:
        """Prints only if the render mode is 'human'."""
        if self.render_mode == 'human':
            print(*args)

    def __init__(self,
                 weights: Weights,
                 session: str,
                 render_mode: str,
                 external_prices: list[float] | np.ndarray | None,
                 external_durations: str | None,
                 external_jobs: str | None,
                 external_hourly_jobs: str | None,
                 plot_config: PlotConfig,
                 steps_per_iteration: int,
                 evaluation_mode: bool = False,
                 workload_gen: WorkloadGenerator | None = None,
                 job_arrival_scale: float = 1.0,
                 jobs_exact_replay: bool = False,
                 output_dir: str = "sessions",
                 jobs_exact_replay_aggregate: bool = False,
                 flush_after_drop_streak: int = 0,
                 enable_oracle: bool = False,
                 external_price_times: np.ndarray | None = None,
                 dispatcher: str = "easy",
                 reservation_depth: int = 1,
                 job_arrival_scale_range: tuple[float, float] | None = None,
                 service_accounting: bool = False) -> None:
        super().__init__()

        if dispatcher not in DISPATCHERS:
            raise ValueError(f"Unknown dispatcher {dispatcher!r}, expected one of {DISPATCHERS}")
        # Agent and baselines always share the dispatcher, so comparisons stay like for like.
        self.dispatcher = dispatcher
        self.reservation_depth = int(reservation_depth)
        if self.reservation_depth < 1:
            raise ValueError(f"reservation_depth must be at least 1, got {reservation_depth!r}")

        self.weights = weights
        self.session = session
        self.render_mode = render_mode
        self.external_prices = external_prices
        self.external_durations = external_durations
        self.external_jobs = external_jobs
        self.external_hourly_jobs = external_hourly_jobs
        self.plot_config = plot_config
        self.steps_per_iteration = steps_per_iteration
        self.evaluation_mode = evaluation_mode
        self.job_arrival_scale = float(job_arrival_scale)
        # With a range, every episode draws its arrival scale uniformly from it (replacing job_arrival_scale).
        self.job_arrival_scale_range = None
        if job_arrival_scale_range is not None:
            low, high = (float(v) for v in job_arrival_scale_range)
            if not 0.0 <= low <= high:
                raise ValueError(f"job_arrival_scale_range must satisfy 0 <= low <= high, got {job_arrival_scale_range!r}")
            self.job_arrival_scale_range = (low, high)
        self.jobs_exact_replay = bool(jobs_exact_replay)
        self.jobs_exact_replay_aggregate = bool(jobs_exact_replay_aggregate)
        self.flush_after_drop_streak = max(0, int(flush_after_drop_streak))
        self.consecutive_drop_steps = 0
        self.oracle = LiquidOracle() if enable_oracle else None
        self.contiguous_oracle = ContiguousOracle() if enable_oracle else None

        self.next_plot_save = self.steps_per_iteration
        # Periodic episode plots during training; parallel training turns them off in all envs but one.
        self.training_plots = True

        # Initialize metrics tracker
        self.metrics = MetricsTracker()
        # Job and work accounting per job class (src/service_accounting.py), off unless asked for
        self.metrics.service_enabled = service_accounting
        self.metrics.reset_service()

        # Initialize cost tracking for long-term analysis
        self.session_dir = f"{output_dir}/{session}"
        self.plots_dir = f"{output_dir}/{session}/plots/"

        self.prices = Prices(self.external_prices)
        # [hour of day, weekday] per external price hour (see prices.load_price_csv). Without it,
        # the price index is taken as hours since a Monday midnight.
        self.price_times = None if external_price_times is None else np.asarray(external_price_times, dtype=np.int32)
        if self.price_times is not None and self.external_prices is not None and len(self.price_times) != len(self.external_prices):
            raise ValueError("external_price_times must have one row per external price")

        # Initialize deterministic RNG, instead of global RNG
        self.np_random = None
        self._seed = None
        self.workload_gen = workload_gen

        if self.external_durations:
            durations_sampler.init(self.external_durations)

        if self.external_jobs and not self.workload_gen:
            self.jobs_sampler = DurationSampler()
            print(f"Loading jobs from {self.external_jobs}")
            self.jobs_sampler.parse_jobs(self.external_jobs, 60)
            print(f"Parsed jobs for {len(self.jobs_sampler.jobs)} hours")
            print(f"Parsed aggregated jobs for {len(self.jobs_sampler.aggregated_jobs)} hours")
            if self.jobs_exact_replay:
                max_raw_jobs = max((len(v) for v in self.jobs_sampler.jobs.values()), default=0)
                if self.jobs_exact_replay_aggregate:
                    print("Jobs replay mode: exact timeline (aggregated per step)")
                else:
                    print("Jobs replay mode: exact timeline (raw jobs per hour)")
                print(f"Max raw jobs per hour: {max_raw_jobs}")
            else:
                self.jobs_sampler.precalculate_hourly_jobs(CORES_PER_NODE, MAX_NODES_PER_JOB)
                print("Jobs replay mode: aggregated hourly templates")
                print(f"Max jobs per hour: {self.jobs_sampler.max_new_jobs_per_hour}")
                print(f"Max job duration: {self.jobs_sampler.max_job_duration}")
                print(f"Parsed hourly jobs for {len(self.jobs_sampler.hourly_jobs)} hours")

        if self.external_hourly_jobs:
            print(f"Loading hourly jobs from {self.external_hourly_jobs}")
            # The sampler is module-global: envs forked from a process that already loaded this
            # file (parallel training) reuse it instead of parsing the log again.
            if getattr(hourly_sampler, "loaded_file", None) != self.external_hourly_jobs:
                hourly_sampler.parse_jobs(self.external_hourly_jobs)
                hourly_sampler.precalculate_hourly_templates(CORES_PER_NODE, MAX_NODES_PER_JOB)
                hourly_sampler.loaded_file = self.external_hourly_jobs
            print(f"Hourly sampler initialized with 24-hour distributions")
        if self.job_arrival_scale_range is not None:
            print(f"Job arrival scale: drawn per episode from {self.job_arrival_scale_range[0]:.2f}-{self.job_arrival_scale_range[1]:.2f}x")
        else:
            print(f"Job arrival scale: {self.job_arrival_scale:.3f}x")

        self.current_step = 0
        self.current_episode = 0

        # Initialize to -1, so that first reset() sets it to 0
        self.episode_idx = -1

        print(f"{self.weights}")
        print(f"prices.MAX_PRICE: {self.prices.MAX_PRICE:.2f}, prices.MIN_PRICE: {self.prices.MIN_PRICE:.2f}")
        print(f"Price Statistics: {self.prices.get_price_stats()}")

        # Initialize reward calculator
        self.reward_calculator = RewardCalculator(self.prices)

        self.metrics.reset_timeline_metrics()
        self.metrics.reset_episode_metrics()
        self._reset_timeline_state(start_index=0)
        # A fresh env still needs one real reset() call before rollout starts. After that,
        # episode boundaries should only roll metrics, not wipe the live simulation state.
        self._timeline_initialized = False

        # actions: - change number of available nodes:
        #   action_type:      0: decrease, 1: maintain, 2: increase
        #   action_magnitude: index into NODE_CHANGE_STEPS (number of nodes to switch)
        self.action_space = spaces.MultiDiscrete([3, len(NODE_CHANGE_STEPS)])

        # Observations are the raw simulation state scaled to roughly [-1, 1] by fixed transforms
        # (see _observation), so they mean the same thing in every curriculum stage and price year.
        n_age_bins = len(QUEUE_AGE_BIN_EDGES) + 1
        n_size_bins = len(QUEUE_SIZE_BIN_EDGES) + 1
        self.observation_space = spaces.Dict({
            # per node: -1 off, 0 idle, (0, 1] remaining booked hours / MAX_JOB_DURATION
            'nodes': spaces.Box(low=-1, high=1, shape=(MAX_NODES,), dtype=np.float32),
            # current decision hour plus the next 23 hours, in units of PRICE_SCALE EUR/MWh
            'predicted_prices': spaces.Box(low=-PRICE_OBS_LIMIT, high=PRICE_OBS_LIMIT, shape=(24,), dtype=np.float32),
            # Summary statistics for all waiting jobs: log-scaled count and core-hours,
            # mean duration / MAX_JOB_DURATION, largest node request / MAX_NODES_PER_JOB
            'pending_job_count': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            'pending_core_hours': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            'pending_avg_duration': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            'pending_max_nodes': spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            # Waiting jobs by age (QUEUE_AGE_BIN_EDGES): log-scaled job counts and core-hours per bin
            'queue_ages': spaces.Box(low=0, high=1, shape=(n_age_bins,), dtype=np.float32),
            'queue_age_core_hours': spaces.Box(low=0, high=1, shape=(n_age_bins,), dtype=np.float32),
            # Waiting jobs by node request (QUEUE_SIZE_BIN_EDGES): log-scaled job counts per bin
            'queue_sizes': spaces.Box(low=0, high=1, shape=(n_size_bins,), dtype=np.float32),
            # [oldest waiting job's age / MAX_JOB_AGE, log-scaled count of jobs past the deferral grace period]
            'queue_oldest': spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32),
            # [sin, cos] of hour of day and of weekday of the current decision hour
            'time_features': spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32),
        })

    def _reset_timeline_state(self, start_index: int) -> None:
        self.prices.reset(start_index=start_index)
        self.metrics.reset_service()  # the queue and the running jobs start empty
        self.consecutive_drop_steps = 0

        self.state = {
            # Initialize all nodes to be 'online but free' (0)
            'nodes': np.zeros(MAX_NODES, dtype=np.int32),
            # Initialize predicted prices array
            'predicted_prices': self.prices.predicted_prices.copy(),
            # Summary statistics for all waiting jobs
            'pending_job_count': np.array([0], dtype=np.int32),
            'pending_core_hours': np.array([0.0], dtype=np.float32),
            'pending_avg_duration': np.array([0.0], dtype=np.float32),
            'pending_max_nodes': np.array([0], dtype=np.int32),
            'queue_ages': np.zeros(len(QUEUE_AGE_BIN_EDGES) + 1, dtype=np.float32),
            'queue_age_core_hours': np.zeros(len(QUEUE_AGE_BIN_EDGES) + 1, dtype=np.float32),
            'queue_sizes': np.zeros(len(QUEUE_SIZE_BIN_EDGES) + 1, dtype=np.float32),
            'queue_oldest': np.zeros(2, dtype=np.float32),
            'time_features': np.zeros(4, dtype=np.float32),
        }

        self.baseline_state = {
            'nodes': np.zeros(MAX_NODES, dtype=np.int32),
        }

        self.cores_available = np.full(MAX_NODES, CORES_PER_NODE, dtype=np.int32)
        self.baseline_cores_available = np.full(MAX_NODES, CORES_PER_NODE, dtype=np.int32)

        # Job tracking: { job_id: {'duration': remaining_hours, 'allocation': [(node_idx1, cores1), ...]}, ... }
        self.running_jobs = {}
        self.baseline_running_jobs = {}

        # All waiting jobs, oldest first
        self.queue = JobQueue()
        self.baseline_queue = JobQueue()

        self.next_job_id = 0  # shared between baseline and normal jobs

    def _pending_work_summary(self) -> dict[str, float | int]:
        """
        Summarize the agent's waiting jobs.

        The reward only needs a few dense signals:
        - instantaneous runnable demand (nodes * cores)
        - longer-horizon remaining work (core-hours)
        - overdue mass after the intentional deferral grace period
        """
        rows = self.queue.rows().astype(np.float32)
        if len(rows) == 0:
            return {
                "pending_job_count": 0,
                "pending_core_demand": 0.0,
                "pending_core_hours": 0.0,
                "pending_avg_duration": 0.0,
                "pending_max_nodes": 0,
                "oldest_age": 0.0,
                "overdue_jobs": 0,
                "overdue_age_core_hours": 0.0,
            }

        durations = rows[:, 0]
        ages = rows[:, 1]
        nodes = rows[:, 2]
        cores = rows[:, 3]
        core_demand = nodes * cores

        grace = float(self.reward_calculator.DEFERRAL_GRACE_HOURS)
        overdue_age = np.clip(ages - grace, a_min=0.0, a_max=None)
        overdue_mask = overdue_age > 0.0

        return {
            "pending_job_count": len(rows),
            "pending_core_demand": float(np.sum(core_demand)),
            "pending_core_hours": float(np.sum(durations * core_demand)),
            "pending_avg_duration": float(np.mean(durations)),
            "pending_max_nodes": int(np.max(nodes)),
            "oldest_age": float(ages[0]),  # the queue is oldest first
            "overdue_jobs": int(np.count_nonzero(overdue_mask)),
            "overdue_age_core_hours": float(np.sum(overdue_age * core_demand)),
        }

    def _update_pending_job_stats(self, summary: dict[str, float | int] | None = None) -> None:
        """Write the waiting-job summary into the observation."""
        if summary is None:
            summary = self._pending_work_summary()
        self.state['pending_job_count'][0] = int(summary["pending_job_count"])
        self.state['pending_core_hours'][0] = float(summary["pending_core_hours"])
        self.state['pending_avg_duration'][0] = float(summary["pending_avg_duration"])
        self.state['pending_max_nodes'][0] = int(summary["pending_max_nodes"])
        self.state['queue_oldest'][:] = (summary["oldest_age"], summary["overdue_jobs"])

        rows = self.queue.rows()
        age_bins = np.searchsorted(QUEUE_AGE_BIN_EDGES, rows[:, 1], side="right")
        core_hours = rows[:, 0].astype(np.float64) * rows[:, 2] * rows[:, 3]
        self.state['queue_ages'][:] = np.bincount(age_bins, minlength=len(QUEUE_AGE_BIN_EDGES) + 1)
        self.state['queue_age_core_hours'][:] = np.bincount(age_bins, weights=core_hours, minlength=len(QUEUE_AGE_BIN_EDGES) + 1)
        size_bins = np.searchsorted(QUEUE_SIZE_BIN_EDGES, rows[:, 2], side="right")
        self.state['queue_sizes'][:] = np.bincount(size_bins, minlength=len(QUEUE_SIZE_BIN_EDGES) + 1)

    def _observation(self) -> dict[str, np.ndarray]:
        """The observation: a scaled copy of the raw state (self.state stays in simulation units)."""
        st = self.state
        log_count = lambda x: np.log1p(np.asarray(x, dtype=np.float64)) / _LOG_MAX_COUNT
        log_core_hours = lambda x: np.log1p(np.asarray(x, dtype=np.float64)) / _LOG_MAX_CORE_HOURS
        nodes = st['nodes']
        obs = {
            'nodes': np.where(nodes < 0, -1.0, nodes / MAX_JOB_DURATION),
            'predicted_prices': np.clip(st['predicted_prices'] / PRICE_SCALE, -PRICE_OBS_LIMIT, PRICE_OBS_LIMIT),
            'pending_job_count': log_count(st['pending_job_count']),
            'pending_core_hours': log_core_hours(st['pending_core_hours']),
            'pending_avg_duration': st['pending_avg_duration'] / MAX_JOB_DURATION,
            'pending_max_nodes': st['pending_max_nodes'] / MAX_NODES_PER_JOB,
            'queue_ages': log_count(st['queue_ages']),
            'queue_age_core_hours': log_core_hours(st['queue_age_core_hours']),
            'queue_sizes': log_count(st['queue_sizes']),
            'queue_oldest': np.array([st['queue_oldest'][0] / MAX_JOB_AGE, log_count(st['queue_oldest'][1])]),
            'time_features': st['time_features'],
        }
        return {k: np.clip(v, self.observation_space[k].low, self.observation_space[k].high).astype(np.float32)
                for k, v in obs.items()}

    def _clock(self) -> tuple[int, int]:
        """
        Hour of day and weekday (0 = Monday) of the current decision hour, i.e. of
        predicted_prices[0]. Prices and job arrivals both follow this clock.
        """
        index = self.prices.price_index - self.prices.PREDICTION_WINDOW
        if self.price_times is not None:
            hour, weekday = self.price_times[index % len(self.price_times)]
            return int(hour), int(weekday)
        return index % 24, (index // 24) % 7

    def _update_time_features(self) -> None:
        hour, weekday = self._clock()
        self.state['time_features'][:] = (
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        )

    @staticmethod
    def _flush_workload_side(
        queue: JobQueue,
        nodes: np.ndarray,
        cores_available: np.ndarray,
        running_jobs: dict[int, dict[str, Any]],
        ledger: ServiceLedger | None,
    ) -> int:
        """
        Drop all outstanding work for one side of the simulation and reset its cluster.

        This is intentionally stronger than a normal episode rollover: waiting jobs and
        still-running jobs are all considered lost so the next episode can start from a
        clean slate.
        """
        flushed_jobs = len(queue) + len(running_jobs)
        if ledger:
            ledger.flush(queue.rows(), running_jobs)

        queue.clear()
        nodes.fill(0)
        cores_available.fill(CORES_PER_NODE)
        running_jobs.clear()
        return int(flushed_jobs)

    def _flush_workload_state(self) -> dict[str, int | float | bool]:
        """Flush both agent and baseline states immediately after a trigger step."""
        agent_jobs_flushed = self._flush_workload_side(
            self.queue,
            self.state['nodes'],
            self.cores_available,
            self.running_jobs,
            self.metrics.service[0] if self.metrics.service else None,
        )
        baseline_jobs_flushed = self._flush_workload_side(
            self.baseline_queue,
            self.baseline_state['nodes'],
            self.baseline_cores_available,
            self.baseline_running_jobs,
            self.metrics.service[1] if self.metrics.service else None,
        )

        self.metrics.current_running_jobs = 0

        if agent_jobs_flushed > 0:
            self.metrics.jobs_flushed += agent_jobs_flushed
            self.metrics.episode_jobs_flushed += agent_jobs_flushed
        if baseline_jobs_flushed > 0:
            self.metrics.baseline_jobs_flushed += baseline_jobs_flushed
            self.metrics.episode_baseline_jobs_flushed += baseline_jobs_flushed

        flush_penalty = self.reward_calculator.loss_penalty(agent_jobs_flushed)

        if agent_jobs_flushed > 0:
            self._update_pending_job_stats()
        self.consecutive_drop_steps = 0

        return {
            "flush_applied": bool(agent_jobs_flushed > 0 or baseline_jobs_flushed > 0),
            "agent_jobs_flushed": agent_jobs_flushed,
            "baseline_jobs_flushed": baseline_jobs_flushed,
            "flush_penalty": float(flush_penalty),
        }

    def _resolve_reset_start_index(self, options: dict[str, Any]) -> int:
        """
        Choose the initial price position for a true timeline reset.

        Normal episode rollovers are continuous and should not call this helper. It is
        only used when the whole simulation timeline is intentionally restarted.
        """
        if "price_start_index" in options:
            if self.prices is not None and self.prices.external_prices is not None:
                n_prices = len(self.prices.external_prices)
                return int(options["price_start_index"]) % n_prices
            return int(options["price_start_index"])

        if self.prices.external_prices is not None:
            if self.evaluation_mode:
                return (self.episode_idx * EPISODE_HOURS) % len(self.prices.external_prices)
            return int(self.np_random.integers(0, len(self.prices.external_prices)))

        # Even the synthetic logic prices benefit from varying the initial phase during training.
        return int(self.np_random.integers(0, self.prices.PREDICTION_WINDOW))

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict]:
        if options is None:
            options = {}

        super().reset(seed=seed)

        # Track which episode this env instance is on
        if not hasattr(self, "episode_idx"):
            self.episode_idx = 0
        else:
            self.episode_idx += 1

        self.metrics.reset_episode_metrics()
        if self.job_arrival_scale_range is not None:
            self.job_arrival_scale = float(self.np_random.uniform(*self.job_arrival_scale_range))

        hard_reset = bool(options.get("hard_reset", False))
        if not self._timeline_initialized or hard_reset:
            # Hard reset: restart prices, queues, nodes, and running jobs.
            # This is only for the very first env reset or for explicit ablations/debug runs.
            start_index = self._resolve_reset_start_index(options)
            self._reset_timeline_state(start_index=start_index)
            self._timeline_initialized = True
        else:
            # Soft reset: keep the ongoing simulation exactly as-is and just start a new
            # reporting window. Any price_start_index request is ignored unless a hard reset
            # is explicitly requested, because jumping the price stream mid-timeline would
            # break continuity.
            self._update_pending_job_stats()
            self.state['predicted_prices'] = self.prices.predicted_prices.copy()
        
        if "price_start_index" in options:
            if self.prices.external_prices is not None:
                n_prices = len(self.prices.external_prices)
                start_index = int(options["price_start_index"]) % n_prices
            else:
                start_index = int(options["price_start_index"])
            self.prices.reset(start_index=start_index)
            self.state["predicted_prices"] = self.prices.predicted_prices.copy()

        if self.oracle is not None or self.contiguous_oracle is not None:
            carried: list = [(int(r[1]), int(r[0]), int(r[2]), int(r[3])) for r in self.queue.rows()]
        if self.oracle is not None:
            self.oracle.reset(carried_jobs=carried if carried else None)
        if self.contiguous_oracle is not None:
            self.contiguous_oracle.reset(carried_jobs=carried if carried else None)

        self._update_time_features()
        return self._observation(), {}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        # Timing convention: `action` was chosen by the policy from the observation
        # returned at the end of the previous step()/reset(). That observation's
        # predicted_prices already forecasts this hour's price (get_current_price() below
        # just reads predicted_prices[0]), so price is known when the action is chosen.
        # Job arrivals are not: this hour's new jobs are generated below, *after* that
        # choice was made, so the action cannot react to them directly. It still affects
        # whether they launch this step (node capacity is adjusted before dispatch), and
        # their downstream consequences (remaining queue) are reflected in the
        # observation returned at the end of this step, which is what the *next* action
        # will be chosen from.
        self.current_step += 1
        self.metrics.current_hour += 1
        self.metrics.total_time_hours += 1
        if self.metrics.current_hour == 1:
            self.current_episode += 1
        self.env_print(Fore.GREEN + f"\n[[[ Starting episode: {self.current_episode}, step: {self.current_step}, hour: {self.metrics.current_hour}" + Fore.RESET)

        current_price = self.prices.get_current_price()
        if self.render_mode == 'human':
            self.env_print("predicted_prices: ", np.array2string(self.state['predicted_prices'], separator=" ", max_line_width=np.inf, formatter={'float_kind': lambda x: "{:05.2f}".format(x)}))

        # Decrement booked time for nodes and complete running jobs
        self.env_print("[1] Processing ongoing jobs...")
        completed_jobs = process_ongoing_jobs(
            self.state['nodes'],
            self.cores_available,
            self.running_jobs,
            self.metrics,
            is_baseline=False,
        )
        if self.render_mode == 'human':
            self.env_print(f"{len(completed_jobs)} jobs completed: [{' '.join(['#' + str(job_id) for job_id in completed_jobs]) if len(completed_jobs) > 0 else ''}]")

        # Age jobs already waiting before admitting this step's new arrivals.
        queue_aged_dropped = self.queue.age(MAX_JOB_AGE)
        ledger = self.metrics.service[0] if self.metrics.service else None
        if ledger:
            ledger.expire(self.queue.expired_rows)

        # Generate new jobs
        self.env_print(f"[2] Generating new jobs...")
        new_jobs_count, new_jobs_durations, new_jobs_nodes, new_jobs_cores = generate_jobs(
            self._clock()[0],
            self.external_jobs, self.external_hourly_jobs, self.external_durations,
            self.workload_gen, self.jobs_sampler if hasattr(self, 'jobs_sampler') else None,
            hourly_sampler, durations_sampler, self.np_random,
            job_arrival_scale=self.job_arrival_scale,
            jobs_exact_replay=self.jobs_exact_replay,
        )

        # Record arriving jobs for oracles (same data the baseline receives)
        if self.oracle is not None:
            self.oracle.record(current_price, new_jobs_durations, new_jobs_nodes, new_jobs_cores)
        if self.contiguous_oracle is not None:
            self.contiguous_oracle.record(current_price, new_jobs_durations, new_jobs_nodes, new_jobs_cores)

        # Add new jobs to the queue; arrivals beyond its capacity are rejected
        self.env_print(f"[2] Adding {new_jobs_count} new jobs to the queue...")
        added, rejected_queue_full = self.queue.add(new_jobs_durations, new_jobs_nodes, new_jobs_cores)
        if ledger:
            ledger.arrive(np.asarray(new_jobs_durations), np.asarray(new_jobs_nodes), np.asarray(new_jobs_cores), added)
            ledger.before_dispatch(len(self.queue))
        if rejected_queue_full > 0:
            self.metrics.jobs_rejected_queue_full += rejected_queue_full
            self.metrics.episode_jobs_rejected_queue_full += rejected_queue_full
        self.metrics.jobs_submitted += new_jobs_count
        self.metrics.episode_jobs_submitted += new_jobs_count

        if self.render_mode == 'human':
            self.env_print("nodes: ", np.array2string(self.state['nodes'], separator=' ', max_line_width=np.inf))
            self.env_print(f"cores_available: {np.array2string(self.cores_available, separator=' ', max_line_width=np.inf)} ({np.sum(self.cores_available)})")
            self.env_print(f">>> adding {new_jobs_count} new jobs to the queue: {' '.join(['[{}h {}x{}]'.format(d, n, c) for d, n, c in zip(new_jobs_durations, new_jobs_nodes, new_jobs_cores)])}")
            self.env_print(f"job_queue ({len(self.queue)} jobs): ", ' '.join(['[{} {} {} {}]'.format(d, a, n, c) for d, a, n, c in self.queue.rows()]))

        # Snapshot the pending queue before launching jobs, for the reward calculation's
        # decision_pending_core_demand input (not something the agent observed when it chose
        # `action` — that choice was already made from the previous step's observation).
        decision_pending_summary = self._pending_work_summary()

        action_type, magnitude_index = action
        action_magnitude = NODE_CHANGE_STEPS[int(magnitude_index)]

        self.env_print(f"[3] Adjusting nodes based on action: type={action_type}, magnitude={action_magnitude}...")
        num_node_changes = adjust_nodes(action_type, action_magnitude, self.state['nodes'], self.cores_available, self.env_print)
        available_cores_before_launch = int(np.sum(self.cores_available))

        # Assign jobs to available nodes
        self.env_print(f"[4] Assigning jobs to available nodes...")

        num_dropped_this_step = queue_aged_dropped + rejected_queue_full
        num_launched_jobs, self.next_job_id = dispatch_jobs(
            self.queue, self.state['nodes'], self.cores_available, self.running_jobs,
            self.next_job_id, self.metrics, is_baseline=False,
            dispatcher=self.dispatcher, reservation_depth=self.reservation_depth
        )

        self.env_print(f"   {num_launched_jobs} jobs launched")

        launched_cores_this_step = max(0, available_cores_before_launch - int(np.sum(self.cores_available)))
        remaining_pending_summary = self._pending_work_summary()
        self._update_pending_job_stats(remaining_pending_summary)

        # Calculate node utilization stats
        num_used_nodes = np.sum(self.state['nodes'] > 0)
        num_on_nodes = np.sum(self.state['nodes'] >= 0)
        num_off_nodes = np.sum(self.state['nodes'] == -1)
        num_idle_nodes = num_on_nodes - num_used_nodes
        num_unprocessed_jobs = len(self.queue)
        average_future_price = float(np.mean(self.state['predicted_prices']))
        num_used_cores = int(num_on_nodes * CORES_PER_NODE - np.sum(self.cores_available))
        if ledger:
            ledger.execute(num_used_cores)
        num_running_jobs = len(self.running_jobs)

        # update stats
        self.metrics.on_nodes.append(num_on_nodes)
        self.metrics.used_nodes.append(num_used_nodes)
        self.metrics.job_queue_sizes.append(num_unprocessed_jobs)
        self.metrics.price_stats.append(current_price)
        self.metrics.launched_jobs_counts.append(num_launched_jobs)
        self.metrics.launched_cores.append(launched_cores_this_step)
        self.metrics.current_running_jobs = num_running_jobs
        self.metrics.episode_running_jobs_counts.append(num_running_jobs)
        self.metrics.episode_on_nodes.append(num_on_nodes)
        self.metrics.episode_used_nodes.append(num_used_nodes)
        self.metrics.episode_used_cores.append(num_used_cores)
        self.metrics.episode_job_queue_sizes.append(num_unprocessed_jobs)
        self.metrics.episode_price_stats.append(current_price)
        self.metrics.episode_launched_jobs_counts.append(num_launched_jobs)
        self.metrics.episode_launched_cores.append(launched_cores_this_step)
        self.metrics.episode_pending_jobs_end = int(remaining_pending_summary["pending_job_count"])
        self.metrics.episode_pending_core_demand_end = float(remaining_pending_summary["pending_core_demand"])
        self.metrics.episode_pending_core_hours_end = float(remaining_pending_summary["pending_core_hours"])
        self.metrics.episode_overdue_jobs_end = int(remaining_pending_summary["overdue_jobs"])
        self.metrics.episode_overdue_age_core_hours_end = float(remaining_pending_summary["overdue_age_core_hours"])

        # Track max queue size
        if num_unprocessed_jobs > self.metrics.max_queue_size_reached:
            self.metrics.max_queue_size_reached = num_unprocessed_jobs
        if num_unprocessed_jobs > self.metrics.episode_max_queue_size_reached:
            self.metrics.episode_max_queue_size_reached = num_unprocessed_jobs

        self.env_print(f"[5] Calculating reward...")

        # Baseline step
        baseline_cost, baseline_cost_off, baseline_power_mwh, baseline_power_off_mwh, self.next_job_id, baseline_num_used_nodes, baseline_num_used_cores = baseline_step(
            self.baseline_state, self.baseline_cores_available, self.baseline_running_jobs,
            current_price, new_jobs_durations, new_jobs_nodes, new_jobs_cores,
            self.next_job_id, self.metrics, self.env_print,
            self.baseline_queue, self.dispatcher, self.reservation_depth
        )

        self.metrics.baseline_cost += baseline_cost
        self.metrics.baseline_cost_off += baseline_cost_off
        self.metrics.episode_baseline_cost += baseline_cost
        self.metrics.episode_baseline_cost_off += baseline_cost_off
        self.metrics.baseline_power_consumption_mwh += baseline_power_mwh
        self.metrics.baseline_power_consumption_off_mwh += baseline_power_off_mwh
        self.metrics.episode_baseline_power_consumption_mwh += baseline_power_mwh
        self.metrics.episode_baseline_power_consumption_off_mwh += baseline_power_off_mwh

        self.metrics.episode_baseline_used_nodes.append(baseline_num_used_nodes)
        self.metrics.episode_baseline_used_cores.append(baseline_num_used_cores)

        step_reward, step_cost, eff_reward_norm, price_reward, idle_penalty_norm, job_age_penalty_norm = self.reward_calculator.calculate(
            num_used_nodes, num_idle_nodes, current_price, average_future_price,
            num_off_nodes, num_unprocessed_jobs, self.weights,
            num_dropped_this_step, self.env_print, num_on_nodes, num_used_cores,
            decision_pending_core_demand=float(decision_pending_summary["pending_core_demand"]),
            remaining_overdue_age_core_hours=float(remaining_pending_summary["overdue_age_core_hours"]),
        )

        self.metrics.episode_reward += step_reward
        step_power_mwh = power_consumption_mwh(num_on_nodes, num_used_cores)
        self.metrics.total_cost += step_cost
        self.metrics.episode_total_cost += step_cost
        self.metrics.total_power_consumption_mwh += step_power_mwh
        self.metrics.episode_total_power_consumption_mwh += step_power_mwh
        if current_price < 0.0:
            self.metrics.negative_price_hours += 1
            self.metrics.agent_neg_price_energy_mwh += step_power_mwh
            self.metrics.agent_neg_price_cost += step_cost
            self.metrics.baseline_off_neg_price_energy_mwh += baseline_power_off_mwh
            self.metrics.baseline_off_neg_price_cost += baseline_cost_off

        # Store normalized reward components for plotting
        self.metrics.eff_rewards.append(eff_reward_norm * 100)
        self.metrics.price_rewards.append(price_reward * 100)
        self.metrics.job_age_penalties.append(job_age_penalty_norm * 100)
        self.metrics.idle_penalties.append(idle_penalty_norm * 100)
        self.metrics.rewards.append(step_reward)
        self.metrics.episode_eff_rewards.append(eff_reward_norm * 100)
        self.metrics.episode_price_rewards.append(price_reward * 100)
        self.metrics.episode_job_age_penalties.append(job_age_penalty_norm * 100)
        self.metrics.episode_idle_penalties.append(idle_penalty_norm * 100)
        self.metrics.episode_rewards.append(step_reward)
        self.metrics.jobs_dropped += num_dropped_this_step
        self.metrics.episode_jobs_dropped += num_dropped_this_step
        if num_dropped_this_step > 0:
            self.consecutive_drop_steps += 1
        else:
            self.consecutive_drop_steps = 0
        if self.consecutive_drop_steps > self.metrics.episode_max_drop_streak:
            self.metrics.episode_max_drop_streak = self.consecutive_drop_steps
        flush_applied = False
        flush_penalty = 0.0
        agent_jobs_flushed = 0
        baseline_jobs_flushed = 0
        terminal_penalty_applied = 0.0
        drop_streak_steps = self.consecutive_drop_steps
        flush_triggered_by_drop_streak = (
            self.flush_after_drop_streak > 0
            and self.consecutive_drop_steps >= self.flush_after_drop_streak
        )
        if flush_triggered_by_drop_streak:
            flush_result = self._flush_workload_state()
            flush_applied = bool(flush_result["flush_applied"])
            flush_penalty = float(flush_result["flush_penalty"])
            agent_jobs_flushed = int(flush_result["agent_jobs_flushed"])
            baseline_jobs_flushed = int(flush_result["baseline_jobs_flushed"])
            previous_step_reward = step_reward
            terminal_penalty_applied = float(self.DROP_STREAK_TERMINATION_PENALTY)
            step_reward = terminal_penalty_applied
            self.metrics.episode_reward += terminal_penalty_applied - previous_step_reward
            if self.metrics.rewards:
                self.metrics.rewards[-1] = terminal_penalty_applied
            if self.metrics.episode_rewards:
                self.metrics.episode_rewards[-1] = terminal_penalty_applied

            post_flush_pending_summary = self._pending_work_summary()
            self.metrics.episode_pending_jobs_end = int(post_flush_pending_summary["pending_job_count"])
            self.metrics.episode_pending_core_demand_end = float(post_flush_pending_summary["pending_core_demand"])
            self.metrics.episode_pending_core_hours_end = float(post_flush_pending_summary["pending_core_hours"])
            self.metrics.episode_overdue_jobs_end = int(post_flush_pending_summary["overdue_jobs"])
            self.metrics.episode_overdue_age_core_hours_end = float(post_flush_pending_summary["overdue_age_core_hours"])

            if flush_applied:
                self.env_print(
                    f"[flush] Drop streak {self.flush_after_drop_streak}+ reached "
                    f"({drop_streak_steps} steps). "
                    f"Dropped outstanding work immediately: "
                    f"agent={agent_jobs_flushed}, baseline={baseline_jobs_flushed}, "
                    f"loss_penalty={flush_penalty:.4f}, terminal_penalty={terminal_penalty_applied:.4f}"
                )
        
        # print stats
        self.env_print(f"[6] End of step stats...")
        if self.render_mode == 'human':
            self.env_print(f"job queue ({len(self.queue)} jobs): ", ' '.join(['[{} {} {} {}]'.format(d, a, n, c) for d, a, n, c in self.queue.rows()]))
            self.env_print(f"{len(self.running_jobs)} running jobs: {' '.join(['[#{}: {}h, {}x{}]'.format(job_id, job_data['duration'], len(job_data['allocation']), int(job_data['allocation'][0][1])) for job_id, job_data in self.running_jobs.items()]) if len(self.running_jobs) > 0 else '[]'}")
        self.env_print(f"launched jobs: {num_launched_jobs}, unprocessed jobs: {num_unprocessed_jobs}")
        self.env_print(f"nodes: ON: {num_on_nodes}, OFF: {num_off_nodes}, used: {num_used_nodes}, IDLE: {num_idle_nodes}. node changes: {num_node_changes}")
        if self.render_mode == 'human':
            self.env_print("nodes: ", np.array2string(self.state['nodes'], separator=" ", max_line_width=np.inf))
            self.env_print(f"cores used: {num_used_cores} out of {num_on_nodes * CORES_PER_NODE} available cores")
            self.env_print(f"cores_available: {np.array2string(self.cores_available, separator=' ', max_line_width=np.inf)} ({np.sum(self.cores_available)})")
        self.env_print(f"price: current: {current_price}, average future: {average_future_price:.4f}")
        self.env_print(f"step reward: {step_reward:.4f}, episode reward: {self.metrics.episode_reward:.4f}")

        truncated = False
        terminated = False
        if flush_triggered_by_drop_streak:
            terminated = True
            truncated = False
        elif self.metrics.current_hour == EPISODE_HOURS:
            if self.render_mode == 'human':
                plot_episode(self, EPISODE_HOURS, MAX_NODES, False, True, self.current_step)
                if self.plot_config.plot_once:
                    raise PlottingComplete
            else:
                # Only do training plots in training mode
                if not self.evaluation_mode and self.training_plots and self.current_step > self.next_plot_save:
                    plot_episode(self, EPISODE_HOURS, MAX_NODES, True, False, self.current_step)
                    self.next_plot_save += self.steps_per_iteration
                    print(self.next_plot_save)
            truncated = True
            terminated = False

        if terminated or truncated:
            # Record episode costs before reset so callbacks/evaluation can read the finished episode.
            if self.oracle is not None:
                self.metrics.episode_oracle_cost = self.oracle.solve()
            if self.contiguous_oracle is not None:
                self.metrics.episode_oracle_contiguous_cost = self.contiguous_oracle.solve()
                self.metrics.episode_oracle_contiguous_unscheduled = self.contiguous_oracle.unscheduled_count
                self.metrics.episode_oracle_contiguous_spillover = self.contiguous_oracle.spillover_count
            self.metrics.record_episode_completion(self.current_episode)
            episode_metrics = dict(self.metrics.episode_costs[-1])
        else:
            episode_metrics = None

        self.state['predicted_prices'] = self.prices.advance_and_get_predicted_prices()
        self._update_time_features()

        if self.render_mode == 'human':
            # go slow to be able to read stuff in human mode
            if not self.plot_config.quick_plot:
                time.sleep(1)

        self.env_print(Fore.GREEN + f"]]]" + Fore.RESET)

        info = {
            "step_cost": step_cost,
            "num_unprocessed_jobs": num_unprocessed_jobs,
            "num_on_nodes": num_on_nodes,
            "episode_jobs_dropped": self.metrics.episode_jobs_dropped,
            "episode_jobs_flushed": self.metrics.episode_jobs_flushed,
            "episode_jobs_lost_total": self.metrics.episode_jobs_dropped + self.metrics.episode_jobs_flushed,
            "episode_flush_applied": flush_applied,
            "episode_flush_triggered_by_drop_streak": flush_triggered_by_drop_streak,
            "drop_streak_steps": drop_streak_steps,
            "drop_streak_flush_armed": flush_triggered_by_drop_streak,
            "step_flush_penalty": flush_penalty,
            "step_terminal_penalty": terminal_penalty_applied,
            "step_jobs_flushed": agent_jobs_flushed,
            "step_baseline_jobs_flushed": baseline_jobs_flushed,
        }
        if episode_metrics is not None:
            # The finished episode's summary, for the training callback (works across subprocess envs).
            info["episode_metrics"] = episode_metrics

        return self._observation(), step_reward, terminated, truncated, info
