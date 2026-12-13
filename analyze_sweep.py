#!/usr/bin/env python3
"""
Workload sweep: aggregate the 27 evaluations per weight combination and arrival scale, write the
tables and draw the paper's sweep figures.

Input is either the grid of run_arrivalscale_grid.py (one eval_main.csv per run directory) or an
archived per-evaluation table (raw_measurements.csv, written by this script):

  python analyze_sweep.py --input-dirs analysis --jobs 23 --out sweep_jobs23
  python analyze_sweep.py --raw <archive>/sweeps/jobs23/raw_measurements.csv --out sweep_jobs23
  python analyze_sweep.py --raw .../jobs26/raw_measurements.csv --reference-scale 0.6 --out sweep_jobs26

Aggregation (src/multi_run_analysis.py): the mean is taken over evaluation seeds, then training
seeds, then training-year pairs; error bars are the sample SD of all 27 evaluations around it.

Outputs in --out:
  multi_run_tables/      raw_measurements.csv and the aggregated tables (CSV, LaTeX per metric)
  decomposition.pdf      savings vs the idle-free baseline, split into price-timing and
                         energy-volume contributions (percentage points of the baseline cost)
  service.pdf            savings, lost jobs, effective price, mean wait
  wait_tails.pdf         mean, P95 and slowest-5% mean wait (only if the evaluations recorded them)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.multi_run_analysis import aggregate_multi_run, export_multi_run, load_multi_run  # noqa: E402

# Order of the paper: balanced, service sweep, price sweep.
MODELS = ["e2p2s6", "e3p3s4", "e4p4s2", "e3p5s2", "e2p6s2"]
COLORS = {"e2p2s6": "#7b4fa6", "e3p3s4": "#d62728", "e4p4s2": "#2ca02c", "e3p5s2": "#1f4fbf",
          "e2p6s2": "#ff8c1a"}
MARKERS = {"e2p2s6": "D", "e3p3s4": "o", "e4p4s2": "^", "e3p5s2": "s", "e2p6s2": "v"}


def add_decomposition(raw: pd.DataFrame) -> pd.DataFrame:
    """Contributions in percentage points of the idle-free baseline cost (paper: Savings Decomposition).

    price  = E_A (p_B - p_A) / K_B,  energy = (K_B - K_A) / K_B - price; they sum to the savings.
    """
    raw = raw.drop(columns=[c for c in raw.columns if c.startswith("signed_")])
    price_eur = raw["power_agent_mwh"] * (raw["eur_per_mwh_baseline_off"] - raw["eur_per_mwh_agent"])
    savings_eur = raw["cost_baseline_off"] - raw["cost_agent"]
    raw["price_savings_eur"] = price_eur
    raw["energy_savings_eur"] = savings_eur - price_eur
    raw["absolute_price_savings_pp"] = 100 * price_eur / raw["cost_baseline_off"]
    raw["absolute_power_savings_pp"] = 100 * (savings_eur - price_eur) / raw["cost_baseline_off"]
    raw["lossy"] = (raw["dropped_jobs"] > 0).astype(float)
    return raw


def load(args) -> pd.DataFrame:
    if args.raw:
        raw = pd.read_csv(args.raw, dtype={"model": "string", "source_csv": "string"})
    else:
        raw = load_multi_run([Path(d) for d in args.input_dirs], jobs=args.jobs)
    raw["model"] = raw["model"].str.replace(r"^v\d+_", "", regex=True)
    return add_decomposition(raw)


def series(total: pd.DataFrame, model: str, metric: str):
    rows = total[total["model"] == model].sort_values("scale")
    return rows[f"{metric}_mean"].to_numpy(), rows[f"{metric}_std_total"].to_numpy()


def arrivals_of(total: pd.DataFrame) -> pd.Series:
    """Mean realised arrivals per hour for each scale (the same for every model)."""
    return total.groupby("scale")["arrivals_mean"].mean()


def reference_line(ax, arrivals: pd.Series, scale: float, x=None):
    if scale in arrivals.index:
        pos = arrivals[scale] if x is None else x[list(arrivals.index).index(scale)]
        ax.axvline(pos, color="black", linestyle=":", linewidth=1.5, label=f"scale = {scale:g}")


def plot_decomposition(total: pd.DataFrame, models: list[str], ref_scale: float, path: Path):
    arrivals = arrivals_of(total)
    x = np.arange(len(arrivals))
    width = 0.8 / (2 * len(models))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for i, model in enumerate(models):
        color = COLORS.get(model, f"C{i}")
        left = x - 0.4 + 2 * i * width + width / 2
        for j, (metric, hatch, alpha) in enumerate((("absolute_price_savings_pp", None, 0.9),
                                                    ("absolute_power_savings_pp", "///", 0.45))):
            mean, sd = series(total, model, metric)
            ax.bar(left + j * width, mean, width, yerr=sd, color=color, alpha=alpha, hatch=hatch,
                   edgecolor=color, linewidth=0.5, error_kw={"elinewidth": 0.7, "capsize": 1.5})
        mean, sd = series(total, model, "savings_vs_baseline_off_pct")
        ax.errorbar(left + width / 2, mean, yerr=sd, color=color, marker=MARKERS.get(model, "o"),
                    markerfacecolor="white", markersize=6, linewidth=2, capsize=2, label=model)
    reference_line(ax, arrivals, ref_scale, x=x)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(x, [f"{a:.0f}" for a in arrivals], rotation=30)
    ax.set_xlabel("Arrivals per hour")
    ax.set_ylabel("Savings vs idle-free baseline (%, pp)")
    ax.grid(axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.9),
                plt.Rectangle((0, 0), 1, 1, facecolor="grey", alpha=0.45, hatch="///")]
    labels += ["price timing (pp)", "energy volume (pp)"]
    ax.legend(handles, labels, loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lines(ax, total, models, metric, **kwargs):
    arrivals = arrivals_of(total)
    for i, model in enumerate(models):
        mean, sd = series(total, model, metric)
        ax.errorbar(arrivals.to_numpy(), mean, yerr=sd, color=COLORS.get(model, f"C{i}"),
                    marker=MARKERS.get(model, "o"), markersize=4, linewidth=1.5, capsize=2,
                    label=model if kwargs.get("label", True) else None,
                    linestyle=kwargs.get("linestyle", "-"), alpha=kwargs.get("alpha", 1.0))


def plot_service(total: pd.DataFrame, models: list[str], ref_scale: float, path: Path):
    arrivals = arrivals_of(total)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    ax = axes[0, 0]
    plot_lines(ax, total, models, "savings_vs_baseline_off_pct")
    plot_lines(ax, total, models, "savings_vs_baseline_pct", linestyle="--", alpha=0.5, label=False)
    ax.plot([], [], color="grey", label="vs idle-free")
    ax.plot([], [], color="grey", linestyle="--", alpha=0.5, label="vs always-on")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set(title="Cost savings", ylabel="%")
    ax = axes[0, 1]
    plot_lines(ax, total, models, "dropped_jobs")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    ax.set(title="Lost jobs", ylabel="Jobs per evaluation")
    ax = axes[1, 0]
    plot_lines(ax, total, models, "eur_per_mwh_agent")
    base = total.groupby("scale")[["eur_per_mwh_baseline_off_mean", "eur_per_mwh_baseline_off_std_total"]].mean()
    ax.plot(arrivals.to_numpy(), base.iloc[:, 0], color="grey", linestyle=":", label="idle-free baseline")
    ax.fill_between(arrivals.to_numpy(), base.iloc[:, 0] - base.iloc[:, 1], base.iloc[:, 0] + base.iloc[:, 1],
                    color="grey", alpha=0.15)
    ax.set(title="Effective electricity price", ylabel="€/MWh")
    ax = axes[1, 1]
    plot_lines(ax, total, models, "mean_wait_h")
    ax.set(title="Mean waiting time", ylabel="Hours")
    for ax in axes.flat:
        reference_line(ax, arrivals, ref_scale)
        ax.set_xlabel("Arrivals per hour")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    axes[1, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_wait_tails(total: pd.DataFrame, models: list[str], ref_scale: float, path: Path):
    arrivals = arrivals_of(total)
    metrics = [("mean_wait_h", "Mean wait"), ("p95_wait_h", "P95 wait"), ("tail_mean_wait_h", "Slowest 5% mean wait")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (metric, title) in zip(axes[0], metrics):
        plot_lines(ax, total, models, metric)
        reference_line(ax, arrivals, ref_scale)
        ax.set(title=title, xlabel="Arrivals per hour", ylabel="Hours")
    for ax, (a, b) in zip(axes[1], [(0, 1), (0, 2), (1, 2)]):
        for i, model in enumerate(models):
            xa, _ = series(total, model, metrics[a][0])
            yb, _ = series(total, model, metrics[b][0])
            ax.scatter(xa, yb, color=COLORS.get(model, f"C{i}"), marker=MARKERS.get(model, "o"), s=18, label=model)
        ax.set(title=f"{metrics[a][1]} vs {metrics[b][1]}", xlabel=f"{metrics[a][1]} (h)", ylabel=f"{metrics[b][1]} (h)")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary(total: pd.DataFrame, models: list[str]):
    """Grand means quoted in the paper's sweep text."""
    cols = [("arrivals", "arr/h", ".0f"), ("savings_vs_baseline_off_pct", "sav%", ".1f"),
            ("absolute_price_savings_pp", "price pp", ".1f"), ("absolute_power_savings_pp", "energy pp", ".1f"),
            ("completion_pct", "compl%", ".2f"), ("mean_wait_h", "wait h", ".1f"), ("lossy", "lossy/27", ".0f")]
    print(f"{'model':8} {'scale':>5} " + " ".join(f"{h:>9}" for _, h, _ in cols))
    for model in models:
        for _, row in total[total["model"] == model].sort_values("scale").iterrows():
            values = [row[f"{m}_mean"] * (27 if m == "lossy" else 1) for m, _, _ in cols]
            print(f"{model:8} {row['scale']:5g} " + " ".join(f"{v:9{f}}" for v, (_, _, f) in zip(values, cols)))
    if "p95_wait_h_mean" in total:
        mean = total["mean_wait_h_mean"]
        print(f"correlation of mean wait with P95 {np.corrcoef(mean, total['p95_wait_h_mean'])[0, 1]:.2f}, "
              f"with slowest-5% mean {np.corrcoef(mean, total['tail_mean_wait_h_mean'])[0, 1]:.2f} "
              f"(over {len(total)} model-scale grand means)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dirs", nargs="+", help="run_arrivalscale_grid.py output (analysis/ or analysis/v2_<weights>)")
    source.add_argument("--raw", help="archived raw_measurements.csv")
    parser.add_argument("--jobs", help="workload of --input-dirs (23 = main trace, 26 = second trace)")
    parser.add_argument("--reference-scale", type=float, default=1.0,
                        help="dotted reference line (1.0 main trace, 0.6 second trace)")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args()

    raw = load(args)
    result = aggregate_multi_run(raw)
    out = Path(args.out)
    export_multi_run(result, out)
    total = result.grand_total
    models = [m for m in MODELS if m in set(total["model"])] + sorted(set(total["model"]) - set(MODELS))
    plot_decomposition(total, models, args.reference_scale, out / "decomposition.pdf")
    plot_service(total, models, args.reference_scale, out / "service.pdf")
    if "p95_wait_h_mean" in total and total["p95_wait_h_mean"].notna().all():
        plot_wait_tails(total, models, args.reference_scale, out / "wait_tails.pdf")
    summary(total, models)
    print(f"tables and figures in {out}")


if __name__ == "__main__":
    main()
