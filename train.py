from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from torchinfo import summary
import os
from src.environment import ComputeClusterEnv, Weights, PlottingComplete
from src.prices import load_price_csv
from src.plot_config import PlotConfig
from src.callbacks import ComputeClusterCallback, LinearDecayCallback
from src.plotter import plot_dashboard, plot_cumulative_savings, plot_episode_summary
import re
import glob
import argparse
import json
import sys
from src.arrival_scale import validate_job_arrival_scale
from src.analysis_naming import build_model_weight_dir_name
from src.evaluation_summary import build_episode_summary_line, mean_occupancy_pct
from src.workloadgen import WorkloadGenerator
from src.workloadgen_cli import add_workloadgen_args, build_workloadgen_config
from src.config import MAX_NODES, CORES_PER_NODE, EPISODE_HOURS
from src.job_management import DISPATCHERS
from src.heuristics import HeuristicPolicy
from src.session_log import log_invocation
from src.validation import ValidationConfig, run_validation, record_result, format_result, format_best
import time


# Train.py passes strings; the env treats "" as falsy in some places and truthy in others.
# To be safe: normalize "" -> None here.
def norm_path(x):
    return None if (x is None or str(x).strip() == "") else x


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """Return numerator/denominator, or None when denominator is not positive."""
    return (numerator / denominator) if denominator > 0 else None


def fmt_optional(value: float | None, precision: int = 2, thousands: bool = False) -> str:
    """Format float values for logs, using 'n/a' when value is undefined."""
    if value is None:
        return "n/a"
    return f"{value:,.{precision}f}" if thousands else f"{value:.{precision}f}"


STEPS_PER_ITERATION = 100000


def vecnormalize_stats_file(model_file: str) -> str:
    """Path of the VecNormalize statistics saved alongside a model checkpoint."""
    return model_file[:-len(".zip")] + "_vecnormalize.pkl"


def main():
    parser = argparse.ArgumentParser(description="Run the Compute Cluster Environment with optional rendering.")
    parser.add_argument('--render', type=str, default='none', choices=['human', 'none'], help='Render mode for the environment (default: none).')
    parser.add_argument('--quick-plot', action='store_true', help='In "human" render mode, skip quickly to the plot (default: False).')
    parser.add_argument('--plot-once', action='store_true', help='In "human" render mode, exit after the first plot.')
    parser.add_argument('--prices', type=str, nargs='?', const="", default="", help='CSV file(s) of hourly electricity prices (Date,Price); several comma-separated files are concatenated in order, e.g. prices_2023.csv,prices_2025.csv')
    parser.add_argument('--job-durations', type=str, nargs='?', const="", default="", help='Path to a file containing job duration samples (for use with durations_sampler)')
    parser.add_argument('--jobs', type=str, nargs='?', const="", default="", help='Path to a file containing job samples (for use with jobs_sampler)')
    parser.add_argument('--hourly-jobs', type=str, nargs='?', const="", default="", help='Path to Slurm log file for hourly statistical sampling (for use with hourly_sampler)')
    parser.add_argument('--job-arrival-scale', type=float, default=1.0, help='Scale sampled arrivals per step (1.0 = unchanged).')
    parser.add_argument('--job-arrival-scale-range', type=str, default="", help="Training only: draw each episode's arrival scale uniformly from LOW,HIGH (e.g. 0.5,2.0) instead of --job-arrival-scale. Evaluation and validation use fixed scales.")
    parser.add_argument('--jobs-exact-replay', action='store_true', help='For --jobs mode, replay raw jobs in timeline order (no template aggregation).')
    parser.add_argument('--jobs-exact-replay-aggregate', action='store_true', help='With --jobs-exact-replay, aggregate each sampled raw time-bin before enqueueing.')
    parser.add_argument('--plot-rewards', action='store_true', help='Per step, plot rewards for all possible num_idle_nodes & num_used_nodes (default: False).')
    parser.add_argument('--plot-eff-reward', action=argparse.BooleanOptionalAction, default=True, help='Include efficiency reward in the plot (dashed line).')
    parser.add_argument('--plot-price-reward', action=argparse.BooleanOptionalAction, default=True, help='Include price reward in the plot (dashed line).')
    parser.add_argument('--plot-idle-penalty', action=argparse.BooleanOptionalAction, default=True, help='Include idle penalty in the plot (dashed line).')
    parser.add_argument('--plot-job-age-penalty', action=argparse.BooleanOptionalAction, default=True, help='Include job age penalty in the plot (dashed line).')
    parser.add_argument('--plot-total-reward', action=argparse.BooleanOptionalAction, default=True, help='Include total reward per step in the dashboard (raw values).')
    parser.add_argument('--plot-price', action=argparse.BooleanOptionalAction, default=True, help='Plot electricity price.')
    parser.add_argument('--plot-online-nodes', action=argparse.BooleanOptionalAction, default=True, help='Plot online nodes.')
    parser.add_argument('--plot-used-nodes', action=argparse.BooleanOptionalAction, default=True, help='Plot used nodes.')
    parser.add_argument('--plot-job-queue', action=argparse.BooleanOptionalAction, default=True, help='Plot job queue.')
    parser.add_argument('--ent-coef', type=float, default=0.0, help='Entropy coefficient for the loss calculation (default: 0.0) (Passed to PPO).')
    parser.add_argument("--efficiency-weight", type=float, default=0.7, help="Weight for efficiency reward")
    parser.add_argument("--price-weight", type=float, default=0.2, help="Weight for price reward")
    parser.add_argument("--idle-weight", type=float, default=0.1, help="Weight for idle penalty")
    parser.add_argument("--job-age-weight", type=float, default=0.0, help="Weight for job age penalty")
    parser.add_argument("--drop-weight", type=float, default=0.0, help="Weight for lost jobs penalty (age expiry or queue-full rejection) (WIP - default 0.0)")
    parser.add_argument("--iter-limit", type=int, default=0, help=f"Max number of training iterations (1 iteration = {STEPS_PER_ITERATION} steps)")
    parser.add_argument("--session", default="default", help="Session ID")
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default="sessions",
        help="Base directory for all output (models, logs, plots). Defaults to 'sessions'.",
    )
    parser.add_argument("--evaluate-savings", action='store_true', help="Load latest model and evaluate long-term savings (no training)")
    parser.add_argument("--oracle", action='store_true', help="Enable both liquid and contiguous oracles alongside simulation: perfect-foresight cost references (the liquid one a lower bound, the contiguous one a greedy relaxed reference).")
    parser.add_argument("--eval-months", type=int, default=13, help="4-week months (2 episodes each) to evaluate for savings analysis (default: 13 = 364 days, a full price year; only used with --evaluate-savings)")
    parser.add_argument("--eval-tag", type=str, default="", help="Appended to the evaluation directory name (e.g. 'prices2024_seed3'), so evaluations on other test prices or seeds do not overwrite each other.")
    add_workloadgen_args(parser)
    parser.add_argument("--plot-dashboard", action="store_true", help="Generate dashboard plot (per-hour panels + cumulative savings).")
    parser.add_argument("--dashboard-hours", type=int, default=24*14, help="Hours to show in dashboard time-series panels (default: 336).")
    parser.add_argument("--dashboard-interval", type=int, default=10000, help="Hours between dashboard plots (default: 10000).")
    parser.add_argument("--model", type=int, default=None, help="Load a specific model by timestep number (e.g. 5000000 loads 5000000.zip).")
    parser.add_argument("--heuristic", type=str, default="", help="With --evaluate-savings: evaluate a rule-based controller instead of a model, e.g. 'demand:headroom=8' or 'price:quantile=0.5,max_wait=12' (see src/heuristics.py).")
    parser.add_argument("--net-arch", type=str, default="64,64", help="Hidden layer sizes for policy and value networks (comma-separated, e.g., '256,128' or '512,256,128')")
    parser.add_argument("--n-steps", type=int, default=64, help="Number of environment steps collected per PPO rollout (default: 64). Increase for larger networks (e.g. 512 for 256x256).")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size for PPO gradient updates (default: 64). Should be <= --n-steps. Increase for larger networks (e.g. 256 for 256x256).")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate (default: 3e-4). Reduce for larger networks (e.g. 1e-4 for 256x256).")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range for policy updates (default: 0.2). Tighten for larger networks (e.g. 0.1 for 256x256).")
    parser.add_argument("--n-epochs", type=int, default=10, help="PPO passes over each rollout per update (default: 10, the SB3 default).")
    parser.add_argument("--target-kl", type=float, default=None, help="Stop an update's remaining passes once the approximate KL to the previous policy exceeds this (e.g. 0.02; default: off).")
    parser.add_argument("--decay-steps", type=int, default=0, help="Decay the learning rate and entropy coefficient linearly to 0 by this total timestep count (e.g. 8000000), across iterations, curriculum stages and resumes. 0 (default) keeps them constant.")
    parser.add_argument("--n-envs", type=int, default=1, help="Number of environments to train on in parallel, each in its own process (default: 1, in-process). --n-steps is per environment, so one update uses n_steps * n_envs steps. Each env is seeded seed + i and starts at its own random point in the price data.")
    parser.add_argument("--normalize-reward", action="store_true", help="Train on rewards scaled by a running estimate of the return's std (VecNormalize, observations untouched). Its statistics are saved next to each checkpoint. Evaluation is unaffected.")
    parser.add_argument("--device", type=str, default="auto", help="Device for training: 'auto' (default, uses CUDA if available), 'cuda', 'cpu'")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (seeds environment, numpy, torch, and PPO)")
    parser.add_argument("--seed-sweep", action="store_true", help="Treat this run as part of a --seeds sweep and isolate outputs under a seed-specific session subdirectory.")
    parser.add_argument("--print-policy", action="store_true", help="Print structure of the policy network.")
    parser.add_argument("--seed-path", default="", help="Path if models are saved by seed (forwarded to train.py) - only used by analyze_seed_occupancy.py, ignored otherwise.")
    parser.add_argument(
        "--flush-after-drop-streak",
        type=int,
        default=0,
        help="Immediately flush and terminate the episode after this many consecutive dropped-job steps (0 disables).",
    )
    parser.add_argument("--dispatcher", type=str, default="easy", choices=DISPATCHERS, help="Job dispatcher for agent and baselines: 'easy' goes oldest job first with EASY backfilling; 'firstfit' starts every queued job that fits now, oldest first (default: easy).")
    parser.add_argument("--reservation-depth", type=int, default=1, help="With --dispatcher easy: number of oldest blocked jobs that get a reservation (1 = EASY, larger approaches conservative backfilling).")
    parser.add_argument("--val-every", type=int, default=0, help="Validate every this many iterations and after the last one (--iter-limit); 0 (default) disables. Results go to validation.jsonl, the best feasible checkpoint to validation_best.json (both next to the models), and to TensorBoard under val/.")
    parser.add_argument("--val-hourly-jobs", type=str, default="", help="Slurm log for the validation workload (hourly sampler; default: --hourly-jobs). Set it in stages that train on --workload-gen to validate on the target workload.")
    parser.add_argument("--val-prices", type=str, default="", help="Price CSV(s) for validation (default: --prices). Never the held-out test year.")
    parser.add_argument("--val-arrival-scales", type=str, default="1.0,1.5", help="Comma-separated arrival scales to validate at (default: 1.0,1.5).")
    parser.add_argument("--val-windows", type=int, default=4, help="Validation windows, spread evenly over the validation prices (default: 4).")
    parser.add_argument("--val-window-episodes", type=int, default=2, help="2-week episodes per validation window (default: 2).")
    parser.add_argument("--val-seed", type=int, default=12345, help="Seed of the validation arrivals; window w uses val_seed + w (default: 12345).")
    parser.add_argument("--val-after-step", type=int, default=0, help="Only checkpoints after this step are candidates for validation_best.json (all are still validated and recorded); set it to the start of the last curriculum stage, so checkpoints that never trained on the target setting are not picked (default: 0 = all).")
    parser.add_argument("--val-min-completion", type=float, default=0.0, help="Also require completing at least this fraction of the jobs the baseline completes, at every scale (default: 0 = off; jobs still queued at a window's end count as not completed, so this acts as a hidden wait limit). A checkpoint is always required to lose no more jobs than the baseline.")

    args = parser.parse_args()
    if args.n_envs < 1:
        parser.error("--n-envs must be at least 1")
    if args.decay_steps < 0:
        parser.error("--decay-steps must not be negative")
    if args.reservation_depth < 1:
        parser.error("--reservation-depth must be at least 1")
    try:
        args.job_arrival_scale = validate_job_arrival_scale(args.job_arrival_scale)
    except ValueError as exc:
        parser.error(str(exc))
    if args.jobs_exact_replay and not norm_path(args.jobs):
        parser.error("--jobs-exact-replay requires --jobs")
    arrival_scale_range = None
    if args.job_arrival_scale_range:
        try:
            arrival_scale_range = tuple(float(x) for x in args.job_arrival_scale_range.split(","))
            assert len(arrival_scale_range) == 2 and 0.0 <= arrival_scale_range[0] <= arrival_scale_range[1]
        except (ValueError, AssertionError):
            parser.error("--job-arrival-scale-range must be LOW,HIGH with 0 <= LOW <= HIGH")
        if args.workload_gen:
            parser.error("--job-arrival-scale-range is not supported with --workload-gen")
    if args.jobs_exact_replay_aggregate and not args.jobs_exact_replay:
        parser.error("--jobs-exact-replay-aggregate requires --jobs-exact-replay")
    if args.workload_gen and args.job_arrival_scale != 1.0:
        print(
            "Warning: --job-arrival-scale is not allowed with --workload-gen; "
            "resetting it to 1.0. Use workload generator arrival settings instead.",
            file=sys.stderr,
        )
        args.job_arrival_scale = 1.0

    prices_file_path = args.prices
    job_durations_file_path = args.job_durations
    jobs_file_path = args.jobs
    hourly_jobs_file_path = args.hourly_jobs

    # Set random seed for reproducibility
    if args.seed is not None:
        set_random_seed(args.seed)
        print(f"Random seed set to: {args.seed}")

    if norm_path(prices_file_path):
        prices, price_times = load_price_csv(prices_file_path)
        print(f"Loaded {len(prices)} prices from CSV: {prices_file_path}")
        # print("First few prices:", prices[:30])
    else:
        prices = None
        price_times = None
        print("No CSV file provided. Using default price generation.")

    weights = Weights(
        efficiency_weight=args.efficiency_weight,
        price_weight=args.price_weight,
        idle_weight=args.idle_weight,
        job_age_weight=args.job_age_weight,
        drop_weight=args.drop_weight
    )

    weights_prefix = f"e{weights.efficiency_weight}_p{weights.price_weight}_i{weights.idle_weight}_a{weights.job_age_weight}_d{weights.drop_weight}"
    session_root = os.path.join(args.output_dir, args.session)
    if args.seed_sweep and args.seed is not None:
        session_root = f"{session_root}/seed_{args.seed}"

    models_dir = f"{session_root}/models/{weights_prefix}/"
    log_dir = f"{session_root}/logs/{weights_prefix}/"
    plots_dir = f"{session_root}/plots/"

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    log_invocation(session_root)

    # Load Workload Generator:

    wg_cfg = build_workloadgen_config(args)
    workload_gen = WorkloadGenerator(wg_cfg) if wg_cfg is not None else None

    plot_config = PlotConfig(
        quick_plot=args.quick_plot,
        plot_once=args.plot_once,
        plot_eff_reward=args.plot_eff_reward,
        plot_price_reward=args.plot_price_reward,
        plot_idle_penalty=args.plot_idle_penalty,
        plot_job_age_penalty=args.plot_job_age_penalty,
        plot_total_reward=args.plot_total_reward,
        plot_price=args.plot_price,
        plot_online_nodes=args.plot_online_nodes,
        plot_used_nodes=args.plot_used_nodes,
        plot_job_queue=args.plot_job_queue,
    )

    def make_env(evaluation_mode: bool) -> ComputeClusterEnv:
        scale_range = None if evaluation_mode else arrival_scale_range
        return ComputeClusterEnv(**env_kwargs(), evaluation_mode=evaluation_mode, job_arrival_scale_range=scale_range,
                                 service_accounting=args.evaluate_savings)

    def env_kwargs(**overrides) -> dict:
        kwargs = dict(weights=weights,
                            session=args.session,
                            render_mode=args.render,
                            external_prices=prices,
                            external_price_times=price_times,
                            external_durations=norm_path(job_durations_file_path),
                            external_jobs=norm_path(jobs_file_path),
                            external_hourly_jobs=norm_path(hourly_jobs_file_path),
                            plot_config=plot_config,
                            steps_per_iteration=STEPS_PER_ITERATION,
                            workload_gen=workload_gen,
                            job_arrival_scale=args.job_arrival_scale,
                            jobs_exact_replay=args.jobs_exact_replay,
                            output_dir=args.output_dir,
                            jobs_exact_replay_aggregate=args.jobs_exact_replay_aggregate,
                            flush_after_drop_streak=args.flush_after_drop_streak,
                            enable_oracle=args.oracle,
                            dispatcher=args.dispatcher,
                            reservation_depth=args.reservation_depth)
        kwargs.update(overrides)
        return kwargs

    # Validation envs: the target workload (--val-hourly-jobs, else --hourly-jobs, else the training
    # workload) and validation prices, built on first use and reused with hard resets.
    val_config = ValidationConfig(
        arrival_scales=tuple(float(x) for x in args.val_arrival_scales.split(",") if x.strip()),
        windows=args.val_windows, episodes_per_window=args.val_window_episodes,
        seed=args.val_seed, min_completion_ratio=args.val_min_completion)
    val_envs = {}

    def make_val_env(arrival_scale: float) -> ComputeClusterEnv:
        # Full-length episodes (no loss barrier), so every checkpoint covers the same hours and arrivals.
        overrides = dict(render_mode="none", evaluation_mode=True, enable_oracle=False,
                         job_arrival_scale=arrival_scale, flush_after_drop_streak=0)
        val_hourly = norm_path(args.val_hourly_jobs) or norm_path(hourly_jobs_file_path)
        if val_hourly:
            overrides.update(external_hourly_jobs=val_hourly, workload_gen=None, external_jobs=None, external_durations=None)
        if norm_path(args.val_prices):
            val_prices, val_times = load_price_csv(args.val_prices)
            overrides.update(external_prices=val_prices, external_price_times=val_times)
        val_env = ComputeClusterEnv(**env_kwargs(**overrides))
        val_env.training_plots = False
        return val_env

    def validate(step: int) -> None:
        t_val = time.time()
        result = run_validation(model, make_val_env, val_config, val_envs)
        best = record_result(models_dir, step, result, min_completion_ratio=args.val_min_completion,
                             after_step=args.val_after_step)
        print(format_result(step, result))
        print(f"  best so far by average wait: {format_best(best)} ({time.time() - t_val:.0f}s)")
        for scale, s in result["scales"].items():
            model.logger.record(f"val/savings_off_pct_x{scale}", s["savings_off_pct"])
            model.logger.record(f"val/completion_ratio_x{scale}", s["completion_ratio"])
            model.logger.record(f"val/jobs_lost_x{scale}", s["jobs_lost"])
            model.logger.record(f"val/avg_wait_h_x{scale}", s["avg_wait_h"])
        model.logger.record("val/savings_off_pct", result["savings_off_pct"])
        model.logger.record("val/feasible", float(result["feasible"]))
        model.logger.dump(model.num_timesteps)

    # The env used for evaluation, and for training with a single env. Creating it also loads the
    # workload data, which parallel envs then share (they are forked from this process).
    env = make_env(args.evaluate_savings)
    env.session_dir = session_root
    env.plots_dir = plots_dir
    env.reset(seed=args.seed)

    train_env = env
    if not args.evaluate_savings:
        if args.n_envs == 1:
            train_env = DummyVecEnv([lambda: Monitor(env)])
        else:
            def subprocess_env(rank: int):
                def _init():
                    sub_env = make_env(False)
                    sub_env.session_dir = session_root
                    sub_env.plots_dir = plots_dir
                    sub_env.training_plots = rank == 0  # one env is enough for the periodic episode plots
                    return Monitor(sub_env)
                return _init
            train_env = SubprocVecEnv([subprocess_env(i) for i in range(args.n_envs)], start_method="fork")
            print(f"Training on {args.n_envs} parallel environments")
        if args.seed is not None:
            train_env.seed(args.seed)  # env i gets seed + i
        # With --normalize-reward, VecNormalize wraps train_env below (fresh or loaded with the model).

    # Check if there are any saved models in models_dir
    model_files = glob.glob(models_dir + "*.zip")
    latest_model_file = None
    evaluation_plots_dir = None
    if args.heuristic:
        if not args.evaluate_savings:
            parser.error("--heuristic requires --evaluate-savings")
        model = HeuristicPolicy(env, args.heuristic)
        selected_model_id = model.label
        tag_suffix = f"_{args.eval_tag}" if args.eval_tag else ""
        evaluation_plots_dir = os.path.join(session_root, "plots-eval", f"heuristic_{model.label}{tag_suffix}")
        print(f"Evaluating heuristic {model.label} ({model.params})")
    elif model_files:
        # Sort the files by extracting the timestep number from the filename and converting it to an integer
        model_files.sort(key=lambda filename: int(re.match(r"(\d+)", os.path.basename(filename)).group()))
        if args.model is not None:
            selected = os.path.join(models_dir, f"{args.model}.zip")
            if os.path.exists(selected):
                latest_model_file = selected
            else:
                print(f"Requested model not found: {selected}. Falling back to latest model.")
                latest_model_file = model_files[-1]
        else:
            latest_model_file = model_files[-1]  # Get the last file after sorting, which should be the one with the most timesteps
        print(f"Found a saved model: {latest_model_file}")
        selected_model_id = int(os.path.basename(latest_model_file).split(".")[0])

        seed_suffix = ""
        if args.seed_path != "":
            seed_suffix = "_train" + args.seed_path + "_evalseed_" + str(args.seed)
        # Keep evaluations under other dispatchers apart from the default easy ones.
        if args.dispatcher != "easy" or args.reservation_depth != 1:
            seed_suffix += f"_{args.dispatcher}{args.reservation_depth}"
        if args.eval_tag:
            seed_suffix += f"_{args.eval_tag}"

        evaluation_plots_dir = os.path.join(
            session_root,
            "plots-eval",
            build_model_weight_dir_name(
                model=selected_model_id,
                efficiency_weight=weights.efficiency_weight,
                price_weight=weights.price_weight,
                idle_weight=weights.idle_weight,
                job_age_weight=weights.job_age_weight,
            ) + seed_suffix,
        )
        if args.normalize_reward and not args.evaluate_savings:
            stats_file = vecnormalize_stats_file(latest_model_file)
            if os.path.exists(stats_file):
                train_env = VecNormalize.load(stats_file, train_env)
                print(f"Loaded reward normalization statistics: {stats_file}")
            else:
                train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True)
                print(f"No reward normalization statistics next to the model ({stats_file}); starting fresh ones.")
        model = PPO.load(latest_model_file, env=train_env, tensorboard_log=log_dir, ent_coef=args.ent_coef, n_steps=args.n_steps, batch_size=args.batch_size, learning_rate=args.learning_rate, clip_range=args.clip_range, n_epochs=args.n_epochs, target_kl=args.target_kl, device=args.device)
    else:
        if args.normalize_reward:
            train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True)
        print(f"Starting a new model training...")
        # Parse network architecture from comma-separated string (e.g., "256,128" -> [256, 128])
        net_arch_layers = [int(x) for x in args.net_arch.split(',')]
        policy_kwargs = dict(
            # pi = policy (actor) network, vf = value function (critic) network
            net_arch=dict(pi=net_arch_layers, vf=net_arch_layers)
        )
        print(f"Network architecture: {net_arch_layers}")
        model = PPO('MultiInputPolicy', train_env, policy_kwargs=policy_kwargs, tensorboard_log=log_dir, ent_coef=args.ent_coef, n_steps=args.n_steps, batch_size=args.batch_size, learning_rate=args.learning_rate, clip_range=args.clip_range, n_epochs=args.n_epochs, target_kl=args.target_kl, device=args.device, verbose=1)

    if not args.heuristic:
        print(f"Device: {model.device}")
    if args.print_policy:
        print(model.policy)
        summary(model.policy, depth=4)

    iters = 0

    # If we're continuing from a saved model, adjust iters so that filenames continue sequentially
    if latest_model_file:
        try:
            # Assumes the filename format is "{models_dir}/{STEPS_PER_ITERATION * iters}.zip"
            iters = int(os.path.basename(latest_model_file).split('.')[0]) // STEPS_PER_ITERATION
        except ValueError:
            # If the filename doesn't follow expected format, default to 0
            iters = 0

    env.set_progress(iters)
    if args.n_envs > 1 and not args.evaluate_savings:
        train_env.env_method("set_progress", iters)

    if args.evaluate_savings:
        if not latest_model_file and not args.heuristic:
            print("Error: No trained model found for evaluation!")
            print(f"Expected model files in: {models_dir}")
            print("Train a model first, then run evaluation mode.")
            return

        print(f"=== EVALUATION MODE ===")
        print(f"Evaluation period: {args.eval_months} months ({args.eval_months * 2} episodes, Each episode = 2 weeks)")
        if evaluation_plots_dir is None:
            raise RuntimeError("Evaluation plots directory could not be determined for the selected model.")
        os.makedirs(evaluation_plots_dir, exist_ok=True)
        env.plots_dir = f"{evaluation_plots_dir}/"
        print(f"Evaluation plots directory: {evaluation_plots_dir}")

        num_episodes = args.eval_months * 2 # 2 episodes per month
        for episode in range(num_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            done = False
            step_count = 0

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                step_count += 1
                if step_count%1000==0:
                    print(f"Episode {episode + 1}, Step {step_count}, Action: {action}, Reward: {reward:.2f}, Total Reward: {episode_reward:.2f}, Total Cost: €{env.metrics.total_cost:.2f}")
                done = terminated or truncated

            if not env.metrics.episode_costs:
                raise RuntimeError("Episode metrics were not recorded before evaluation summary output.")

            episode_data = env.metrics.episode_costs[-1]
            agent_occupancy_cores_pct = mean_occupancy_pct(env.metrics.episode_used_cores, CORES_PER_NODE * MAX_NODES)
            baseline_occupancy_cores_pct = mean_occupancy_pct(env.metrics.episode_baseline_used_cores, CORES_PER_NODE * MAX_NODES)
            agent_occupancy_nodes_pct = mean_occupancy_pct(env.metrics.episode_used_nodes, MAX_NODES)
            baseline_occupancy_nodes_pct = mean_occupancy_pct(env.metrics.episode_baseline_used_nodes, MAX_NODES)
            summary_line = build_episode_summary_line(
                episode_number=episode + 1,
                episode_data=episode_data,
                timeline_max_queue=env.metrics.max_queue_size_reached,
                agent_occupancy_cores_pct=agent_occupancy_cores_pct,
                baseline_occupancy_cores_pct=baseline_occupancy_cores_pct,
                agent_occupancy_nodes_pct=agent_occupancy_nodes_pct,
                baseline_occupancy_nodes_pct=baseline_occupancy_nodes_pct,
            )
            if args.oracle:
                liq = float(episode_data.get('oracle_cost', 0.0))
                con = float(episode_data.get('oracle_contiguous_cost', 0.0))
                if liq != 0.0:
                    summary_line += f", OracleLiq=€{liq:.0f}"
                if con != 0.0:
                    above = float(episode_data['agent_cost']) - con
                    summary_line += f", OracleCon=€{con:.0f}, AboveOracleCon=€{above:.0f}"
            print(summary_line)

        print(f"\nEvaluation complete! Generated {num_episodes} episodes of cost data.")

        # Generate cumulative savings plot
        session_dir = evaluation_plots_dir
        try:
            results = plot_cumulative_savings(env, env.metrics.episode_costs, session_dir, save=True, show=args.render == 'human')
            plot_episode_summary(env, env.metrics.episode_costs, session_dir, save=True, show=args.render == 'human', suffix=f"eval_{args.eval_months}m")
            if results:
                annual_factor = 365.0 / (args.eval_months * 2 * EPISODE_HOURS / 24)  # a "month" is 2 episodes = 28 days
                print(f"\n=== CUMULATIVE SAVINGS ANALYSIS ===")
                print(f"\nVs Baseline (with idle nodes):")
                print(f"  Total Savings: €{results['total_savings']:,.0f}")
                print(f"  Average Monthly Reduction (avg monthly flat-cost %): {results['avg_monthly_savings_pct']:.1f}%")
                print(f"  Annual Savings Rate: €{results['total_savings'] * annual_factor:,.0f}/year")

                print(f"\nVs Baseline_off (no idle nodes):")
                print(f"  Total Savings: €{results['total_savings_off']:,.0f}")
                print(f"  Average Monthly Reduction (avg monthly flat-cost %): {results['avg_monthly_savings_pct_off']:.1f}%")
                print(f"  Annual Savings Rate: €{results['total_savings_off'] * annual_factor:,.0f}/year")

                # Calculate job metrics across all episodes
                total_jobs_submitted = sum(ep['jobs_submitted'] for ep in env.metrics.episode_costs)
                total_jobs_launched = sum(int(ep.get('jobs_launched', ep['jobs_completed'])) for ep in env.metrics.episode_costs)
                total_jobs_completed = sum(ep['jobs_completed'] for ep in env.metrics.episode_costs)
                total_baseline_submitted = sum(ep['baseline_jobs_submitted'] for ep in env.metrics.episode_costs)
                total_baseline_launched = sum(int(ep.get('baseline_jobs_launched', ep['baseline_jobs_completed'])) for ep in env.metrics.episode_costs)
                total_baseline_completed = sum(ep['baseline_jobs_completed'] for ep in env.metrics.episode_costs)
                avg_wait_time = sum(ep['avg_wait_time'] * int(ep.get('jobs_launched', ep['jobs_completed'])) for ep in env.metrics.episode_costs) / total_jobs_launched if total_jobs_launched > 0 else 0
                avg_baseline_wait_time = sum(ep['baseline_avg_wait_time'] * int(ep.get('baseline_jobs_launched', ep['baseline_jobs_completed'])) for ep in env.metrics.episode_costs) / total_baseline_launched if total_baseline_launched > 0 else 0
                avg_max_queue = sum(ep['max_queue_size'] for ep in env.metrics.episode_costs) / len(env.metrics.episode_costs)
                avg_baseline_max_queue = sum(ep['baseline_max_queue_size'] for ep in env.metrics.episode_costs) / len(env.metrics.episode_costs)
                avg_pending_jobs_end = sum(int(ep.get('pending_jobs_end', 0)) for ep in env.metrics.episode_costs) / len(env.metrics.episode_costs)
                avg_overdue_jobs_end = sum(int(ep.get('overdue_jobs_end', 0)) for ep in env.metrics.episode_costs) / len(env.metrics.episode_costs)
                total_agent_cost = sum(float(ep['agent_cost']) for ep in env.metrics.episode_costs)
                total_baseline_cost = sum(float(ep['baseline_cost']) for ep in env.metrics.episode_costs)
                total_baseline_off_cost = sum(float(ep['baseline_cost_off']) for ep in env.metrics.episode_costs)
                total_jobs_dropped = sum(int(ep.get('jobs_lost_total', ep.get('jobs_dropped', 0))) for ep in env.metrics.episode_costs)
                total_baseline_jobs_dropped = sum(int(ep.get('baseline_jobs_lost_total', ep.get('baseline_jobs_dropped', 0))) for ep in env.metrics.episode_costs)
                total_agent_power_mwh = sum(float(ep.get('agent_power_consumption_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_power_mwh = sum(float(ep.get('baseline_power_consumption_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_off_power_mwh = sum(float(ep.get('baseline_power_consumption_off_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_agent_prop_power_mwh = sum(float(ep.get('agent_prop_power_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_prop_power_mwh = sum(float(ep.get('baseline_prop_power_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_off_prop_power_mwh = sum(float(ep.get('baseline_off_prop_power_mwh', 0.0)) for ep in env.metrics.episode_costs)
                total_agent_prop_cost = sum(float(ep.get('agent_prop_cost', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_prop_cost = sum(float(ep.get('baseline_prop_cost', 0.0)) for ep in env.metrics.episode_costs)
                total_baseline_off_prop_cost = sum(float(ep.get('baseline_off_prop_cost', 0.0)) for ep in env.metrics.episode_costs)
                total_savings_prop_cost_vs_baseline = total_baseline_prop_cost - total_agent_prop_cost
                total_savings_prop_cost_vs_baseline_off = total_baseline_off_prop_cost - total_agent_prop_cost
                total_agent_mean_price = (total_agent_cost / total_agent_power_mwh) if total_agent_power_mwh > 0 else 0.0
                total_baseline_mean_price = (total_baseline_cost / total_baseline_power_mwh) if total_baseline_power_mwh > 0 else 0.0
                total_baseline_off_mean_price = (total_baseline_off_cost / total_baseline_off_power_mwh) if total_baseline_off_power_mwh > 0 else 0.0
                total_agent_prop_mean_price = (total_agent_prop_cost / total_agent_prop_power_mwh) if total_agent_prop_power_mwh > 0 else 0.0
                total_baseline_prop_mean_price = (total_baseline_prop_cost / total_baseline_prop_power_mwh) if total_baseline_prop_power_mwh > 0 else 0.0
                total_baseline_off_prop_mean_price = (total_baseline_off_prop_cost / total_baseline_off_prop_power_mwh) if total_baseline_off_prop_power_mwh > 0 else 0.0
                prop_savings_pct_vs_baseline = safe_ratio(total_savings_prop_cost_vs_baseline * 100.0, total_baseline_prop_cost)
                prop_savings_pct_vs_baseline_off = safe_ratio(total_savings_prop_cost_vs_baseline_off * 100.0, total_baseline_off_prop_cost)
                total_agent_completion_rate = (total_jobs_completed / total_jobs_submitted * 100) if total_jobs_submitted > 0 else 0.0
                total_baseline_completion_rate = (total_baseline_completed / total_baseline_submitted * 100) if total_baseline_submitted > 0 else 0.0
                total_savings_vs_baseline = total_baseline_cost - total_agent_cost
                total_savings_vs_baseline_off = total_baseline_off_cost - total_agent_cost
                total_agent_cost_per_1000_completed = safe_ratio(total_agent_cost * 1000.0, total_jobs_completed)
                total_baseline_cost_per_1000_completed = safe_ratio(total_baseline_cost * 1000.0, total_baseline_completed)
                # baseline_off is a cost variant of baseline scheduling, so it uses the same completed-job count.
                total_baseline_off_cost_per_1000_completed = safe_ratio(total_baseline_off_cost * 1000.0, total_baseline_completed)
                total_dropped_jobs_per_saved_euro = safe_ratio(total_jobs_dropped, total_savings_vs_baseline) if total_savings_vs_baseline > 0 else None
                total_dropped_jobs_per_saved_euro_off = safe_ratio(total_jobs_dropped, total_savings_vs_baseline_off) if total_savings_vs_baseline_off > 0 else None
                arrivals_per_hour_by_episode = [float(ep['jobs_submitted']) / float(EPISODE_HOURS) for ep in env.metrics.episode_costs]
                mean_arrivals_per_hour = (sum(arrivals_per_hour_by_episode) / len(arrivals_per_hour_by_episode)) if arrivals_per_hour_by_episode else 0.0
                arrivals_variance = (
                    sum((x - mean_arrivals_per_hour) ** 2 for x in arrivals_per_hour_by_episode) / len(arrivals_per_hour_by_episode)
                ) if arrivals_per_hour_by_episode else 0.0
                std_arrivals_per_hour = arrivals_variance ** 0.5

                print(f"\n=== JOB PROCESSING METRICS ===")
                print(f"\nAgent:")
                print(f"  Jobs Launched: {total_jobs_launched:,} / {total_jobs_submitted:,}")
                print(f"  Jobs Completed: {total_jobs_completed:,} / {total_jobs_submitted:,} ({total_agent_completion_rate:.1f}%)")
                print(f"  Average Wait Time: {avg_wait_time:.1f} hours")
                print(f"  Average Max Queue Size: {avg_max_queue:.0f}")
                print(f"  Average Pending Jobs At Episode End: {avg_pending_jobs_end:.1f}")
                print(f"  Average Overdue Jobs At Episode End: {avg_overdue_jobs_end:.1f}")
                print(f"  Total Cost: €{total_agent_cost:,.0f}")
                print(f"  Job Arrivals/Hour (mean ± std): {mean_arrivals_per_hour:.2f} ± {std_arrivals_per_hour:.2f}")

                print(f"\nBaseline:")
                print(f"  Jobs Launched: {total_baseline_launched:,} / {total_baseline_submitted:,}")
                print(f"  Jobs Completed: {total_baseline_completed:,} / {total_baseline_submitted:,} ({total_baseline_completion_rate:.1f}%)")
                print(f"  Average Wait Time: {avg_baseline_wait_time:.1f} hours")
                print(f"  Average Max Queue Size: {avg_baseline_max_queue:.0f}")
                print(f"  Baseline Total Cost: €{total_baseline_cost:,.0f}")
                print(f"  Baseline_off Total Cost: €{total_baseline_off_cost:,.0f}")

                print(f"\n=== COST PER 1,000 COMPLETED JOBS ===")
                print(f"  Agent:        {fmt_optional(total_agent_cost_per_1000_completed, 2, thousands=True)} €/1k jobs")
                print(f"  Baseline:     {fmt_optional(total_baseline_cost_per_1000_completed, 2, thousands=True)} €/1k jobs")
                print(f"  Baseline_off: {fmt_optional(total_baseline_off_cost_per_1000_completed, 2, thousands=True)} €/1k jobs")

                print(f"\n=== AGENT LOST JOBS PER SAVED EURO ===")
                print(f"  Total Lost Jobs (Agent): {total_jobs_dropped:,}")
                print(f"  Total Lost Jobs (Baseline): {total_baseline_jobs_dropped:,}")
                print(f"  Vs Baseline:     {fmt_optional(total_dropped_jobs_per_saved_euro, 6)} jobs/€")
                print(f"  Vs Baseline_off: {fmt_optional(total_dropped_jobs_per_saved_euro_off, 6)} jobs/€")


                print(f"\n=== POWER & PRICE METRICS (TOTAL OVER EVALUATION) ===")
                print(f"  Agent:        Power={total_agent_prop_power_mwh:,.1f} MWh, Mean Price={total_agent_prop_mean_price:.2f} €/MWh")
                print(f"  Baseline:     Power={total_baseline_prop_power_mwh:,.1f} MWh, Mean Price={total_baseline_prop_mean_price:.2f} €/MWh")
                print(f"  Baseline_off: Power={total_baseline_off_prop_power_mwh:,.1f} MWh, Mean Price={total_baseline_off_prop_mean_price:.2f} €/MWh")
                print("  Note: the monthly reduction above is an average of monthly flat-cost percentages;")
                print("        the proportional savings below are total-over-evaluation ratios on proportional costs.")
                print(f"\n=== PROPORTIONAL COST SAVINGS (TOTAL OVER EVALUATION) ===")
                print(f"  Vs Baseline:     €{total_savings_prop_cost_vs_baseline:,.0f}, {fmt_optional(prop_savings_pct_vs_baseline, 1)}%")
                print(f"  Vs Baseline_off: €{total_savings_prop_cost_vs_baseline_off:,.0f}, {fmt_optional(prop_savings_pct_vs_baseline_off, 1)}%")

                if args.oracle:
                    total_oracle_liquid_cost = env.metrics.oracle_cost
                    total_oracle_contiguous_cost = env.metrics.oracle_contiguous_cost
                    print("\n=== ORACLE BENCHMARKS (PERFECT-FORESIGHT REFERENCES) ===")
                    if total_oracle_liquid_cost != 0.0:
                        print("\n  Liquid Oracle (optimistic — allows job splitting):")
                        print(f"    Total Cost:                        €{total_oracle_liquid_cost:,.0f}")
                        liq_window = total_baseline_off_cost - total_oracle_liquid_cost
                        liq_capture = safe_ratio((total_baseline_off_cost - total_agent_cost) * 100.0, liq_window)
                        print(f"    Max Shifting Window (fluid):       €{liq_window:,.0f}  (baseline_off - oracle_liq)")
                        print(f"    Agent Capture Rate:                {fmt_optional(liq_capture, 1)}%")
                    if total_oracle_contiguous_cost != 0.0:
                        total_oracle_contiguous_unscheduled = env.metrics.oracle_contiguous_unscheduled
                        print("\n  Contiguous Oracle (relaxed reference, greedy — honors job continuity):")
                        print(f"    Total Cost:                        €{total_oracle_contiguous_cost:,.0f}")
                        con_window = total_baseline_off_cost - total_oracle_contiguous_cost
                        con_capture = safe_ratio((total_baseline_off_cost - total_agent_cost) * 100.0, con_window)
                        agent_above = total_agent_cost - total_oracle_contiguous_cost
                        print(f"    Max Shifting Window (real jobs):   €{con_window:,.0f}  (baseline_off - oracle_jcg)")
                        print(f"    Agent Gap to Oracle:               €{agent_above:,.0f}  (agent - oracle_jcg)")
                        print(f"    Agent Capture Rate:                {fmt_optional(con_capture, 1)}%")
                        agent_above_rel = safe_ratio((total_agent_cost - total_oracle_contiguous_cost) * 100.0, total_oracle_contiguous_cost)
                        print(f"    Agent above oracle (rel):          {fmt_optional(agent_above_rel, 1)}%")
                        oracle_below_rel = safe_ratio((total_agent_cost - total_oracle_contiguous_cost) * 100.0, total_agent_cost)
                        print(f"    Oracle below agent (rel):          {fmt_optional(oracle_below_rel, 1)}%")
                        oracle_below_bl_rel = safe_ratio((total_baseline_off_cost - total_oracle_contiguous_cost) * 100.0, total_baseline_off_cost)
                        print(f"    Oracle below baseline (rel):          {fmt_optional(oracle_below_bl_rel, 1)}%")
                        oba_vs_obb = (
                            safe_ratio(oracle_below_rel * 100.0, oracle_below_bl_rel)
                            if (oracle_below_rel is not None and oracle_below_bl_rel is not None)
                            else None
                        )
                        print(f"    oba vs obb:          {fmt_optional(oba_vs_obb, 1)}%")
                        total_oracle_contiguous_spillover = env.metrics.oracle_contiguous_spillover
                        if total_oracle_contiguous_unscheduled > 0:
                            print(f"    Unscheduled Jobs (oracle):         {total_oracle_contiguous_unscheduled}  (capacity-blocked)")
                        if total_oracle_contiguous_spillover > 0:
                            print(f"    Cross-Episode Spillover (oracle):  {total_oracle_contiguous_spillover}  (carried to next episode)")
                    if total_oracle_liquid_cost != 0.0 and total_oracle_contiguous_cost != 0.0:
                        continuity_cost = total_oracle_contiguous_cost - total_oracle_liquid_cost
                        print(f"\n  Continuity Constraint Cost:        €{continuity_cost:,.0f}  (oracle_jcg - oracle_liq)")

                # Machine-readable totals (analyze_eval_seeds.py averages them over evaluation seeds).
                summary = {
                    "model_step": selected_model_id, "heuristic": args.heuristic or None, "prices": args.prices, "eval_months": args.eval_months,
                    "episodes": len(env.metrics.episode_costs), "seed": args.seed,
                    "job_arrival_scale": args.job_arrival_scale, "dispatcher": args.dispatcher,
                    "reservation_depth": args.reservation_depth,
                    "agent_cost": total_agent_cost, "baseline_cost": total_baseline_cost,
                    "baseline_off_cost": total_baseline_off_cost,
                    "savings_pct": safe_ratio(total_savings_vs_baseline * 100.0, total_baseline_cost),
                    "savings_off_pct": safe_ratio(total_savings_vs_baseline_off * 100.0, total_baseline_off_cost),
                    "avg_monthly_savings_pct": results["avg_monthly_savings_pct"],
                    "avg_monthly_savings_pct_off": results["avg_monthly_savings_pct_off"],
                    "prop_savings_pct": prop_savings_pct_vs_baseline,
                    "prop_savings_off_pct": prop_savings_pct_vs_baseline_off,
                    "jobs_submitted": total_jobs_submitted, "jobs_completed": total_jobs_completed,
                    "baseline_jobs_completed": total_baseline_completed,
                    "completion_pct": total_agent_completion_rate, "baseline_completion_pct": total_baseline_completion_rate,
                    "jobs_lost": total_jobs_dropped, "baseline_jobs_lost": total_baseline_jobs_dropped,
                    # Lost jobs by cause: queue-full rejections (arrivals when the queue holds MAX_QUEUE_SIZE
                    # jobs) and age expiry (the rest); peak queue length over the evaluation.
                    "jobs_rejected_queue_full": env.metrics.jobs_rejected_queue_full,
                    "jobs_expired": total_jobs_dropped - env.metrics.jobs_rejected_queue_full,
                    "baseline_jobs_rejected_queue_full": env.metrics.baseline_jobs_rejected_queue_full,
                    "baseline_jobs_expired": total_baseline_jobs_dropped - env.metrics.baseline_jobs_rejected_queue_full,
                    "max_queue": env.metrics.max_queue_size_reached,
                    "baseline_max_queue": env.metrics.baseline_max_queue_size_reached,
                    "avg_wait_h": avg_wait_time, "baseline_avg_wait_h": avg_baseline_wait_time,
                    "agent_mean_price": total_agent_prop_mean_price, "baseline_off_mean_price": total_baseline_off_prop_mean_price,
                    "agent_energy_mwh": total_agent_power_mwh, "baseline_off_energy_mwh": total_baseline_off_power_mwh,
                    # Exposure to negative prices: hours with a price below zero, and energy and cost in them.
                    "negative_price_hours": env.metrics.negative_price_hours,
                    "agent_neg_price_energy_mwh": env.metrics.agent_neg_price_energy_mwh,
                    "agent_neg_price_cost": env.metrics.agent_neg_price_cost,
                    "baseline_off_neg_price_energy_mwh": env.metrics.baseline_off_neg_price_energy_mwh,
                    "baseline_off_neg_price_cost": env.metrics.baseline_off_neg_price_cost,
                }
                if args.oracle:
                    summary["oracle_liquid_cost"] = env.metrics.oracle_cost
                    summary["oracle_contiguous_cost"] = env.metrics.oracle_contiguous_cost
                    summary["capture_liquid_pct"] = safe_ratio(total_savings_vs_baseline_off * 100.0, total_baseline_off_cost - env.metrics.oracle_cost)
                    summary["capture_contiguous_pct"] = safe_ratio(total_savings_vs_baseline_off * 100.0, total_baseline_off_cost - env.metrics.oracle_contiguous_cost)
                # Job and work accounting per side over the whole evaluation (src/service_accounting.py):
                # loss causes, queue capacity, waiting-time percentiles, executed and unfinished work, job classes
                # (switched on for --evaluate-savings, see make_env).
                service = {
                    "agent": env.metrics.service[0].summary(env.queue.rows(), env.running_jobs),
                    "baseline": env.metrics.service[1].summary(env.baseline_queue.rows(), env.baseline_running_jobs),
                }
                agent_s, base_s = service["agent"], service["baseline"]
                summary.update({
                    "wait_p95_h": agent_s["wait_h"]["p95"], "wait_p99_h": agent_s["wait_h"]["p99"],
                    "wait_max_h": agent_s["wait_h"]["max"],
                    "max_queue_before_dispatch": agent_s["queue"]["max_before_dispatch"],
                    "hours_at_capacity": agent_s["queue"]["hours_at_capacity"],
                    "hours_with_rejection": agent_s["queue"]["hours_with_rejection"],
                    "executed_core_hours": agent_s["core_hours"]["executed"],
                    "baseline_executed_core_hours": base_s["core_hours"]["executed"],
                    # Work still waiting or left to run at the end, agent minus baseline, in % of the arrived work.
                    "excess_unfinished_pct": safe_ratio(100.0 * (
                        agent_s["core_hours"]["end_queued"] + agent_s["core_hours"]["end_running_remaining"]
                        - base_s["core_hours"]["end_queued"] - base_s["core_hours"]["end_running_remaining"]),
                        agent_s["core_hours"]["arrived"]),
                    "service": service,
                })
                summary_path = os.path.join(evaluation_plots_dir, "eval_summary.json")
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=2)
                print(f"\nSummary written to {summary_path}")
        except Exception as e:
            print(f"Could not generate cumulative savings plot: {e}")

        # Optional: single dashboard plot combining the per-hour traces from the LAST episode
        # and cumulative savings across all evaluated episodes.
        if args.plot_dashboard:
            try:
                plot_dashboard(
                    env,
                    num_hours=args.dashboard_hours,
                    max_nodes=335,
                    save=True,
                    show=(args.render == "human"),
                    suffix=f"eval_{args.eval_months}m",
                )
            except Exception as e:
                print(f"Could not generate dashboard plot: {e}")

        print("\nEvaluation complete!")
        env.close()
        return

    try:
        while True:
            print(f"Training iteration {iters + 1} ({STEPS_PER_ITERATION * (iters + 1)} steps)...")
            iters += 1
            t0 = time.time()
            if (iters+1)%10==0:
                print(f"Running... at {iters + 1} of {STEPS_PER_ITERATION * (iters + 1)} steps")
            if args.iter_limit > 0 and iters > args.iter_limit:
                print(f"iterations limit ({args.iter_limit}) reached: {iters}.")
                break
            try:
                if args.plot_dashboard and iters > 1 and (STEPS_PER_ITERATION * (iters - 1)) % args.dashboard_interval == 0:  # Only plot after the first iteration to avoid empty data
                    try:
                        plot_dashboard(
                            env,
                            num_hours=args.dashboard_hours,
                            max_nodes=335,
                            save=True,
                            show=False,
                            suffix=STEPS_PER_ITERATION * iters,
                        )
                    except Exception as e:
                        print(f"Dashboard plot failed (non-fatal): {e}")
                        
                callbacks = [ComputeClusterCallback()]
                if args.decay_steps > 0:
                    callbacks.append(LinearDecayCallback(args.learning_rate, args.ent_coef, args.decay_steps))
                model.learn(total_timesteps=STEPS_PER_ITERATION, reset_num_timesteps=False, tb_log_name=f"PPO", callback=callbacks)
                print(f"Iteration {iters} finished in {time.time()-t0:.2f}s")
                model.save(f"{models_dir}/{STEPS_PER_ITERATION * iters}.zip")
                if isinstance(train_env, VecNormalize):
                    train_env.save(vecnormalize_stats_file(f"{models_dir}/{STEPS_PER_ITERATION * iters}.zip"))
                if args.val_every > 0 and (iters % args.val_every == 0 or iters == args.iter_limit):
                    validate(STEPS_PER_ITERATION * iters)


            except PlottingComplete:
                print("Plotting complete, terminating training...")
                break
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    finally:
        print("Exiting training...")
        if train_env is not env:
            train_env.close()
        for val_env in val_envs.values():
            val_env.close()
        env.close()

if __name__ == "__main__":
    main()
