"""
analyze_sweep.py: the decomposition sums to the savings, both inputs (grid outputs and an
archived raw_measurements.csv) give the same aggregation, and all figures are written.

  python -m test.test_analyze_sweep
"""

import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_sweep import add_decomposition

YEARS, TRAINING_SEEDS, EVALUATION_SEEDS = (2023, 2024, 2025), (1, 2, 3), (101, 201, 301)


def grid(models=("e2p2s6", "e4p4s2"), scales=(0.5, 1.0, 2.0), tails=False):
    """A consistent balanced grid: costs follow from energy and effective prices."""
    rng = np.random.default_rng(0)
    rows = []
    for model, scale, year, train, seed in product(models, scales, YEARS, TRAINING_SEEDS, EVALUATION_SEEDS):
        e_b, p_b = 100 * scale + rng.normal(0, 2), 90 + rng.normal(0, 3)
        e_a, p_a = e_b * rng.uniform(0.85, 1.0), p_b * rng.uniform(0.75, 0.95)
        e_on = e_b * 1.5
        row = {"model": model, "scale": scale, "eval_year": year, "training_seed": train, "eval_seed": seed,
               "arrivals": 360 * scale + rng.normal(0, 1),
               "power_agent_mwh": e_a, "power_baseline_off_mwh": e_b, "power_baseline_mwh": e_on,
               "eur_per_mwh_agent": p_a, "eur_per_mwh_baseline_off": p_b, "eur_per_mwh_baseline": p_b,
               "cost_agent": e_a * p_a, "cost_baseline_off": e_b * p_b, "cost_baseline": e_on * p_b,
               "completion_pct": 99.9, "mean_wait_h": 3 * scale + rng.uniform(0, 1),
               "dropped_jobs": float(rng.integers(0, 3) if scale > 1 else 0)}
        row["savings_vs_baseline_off_pct"] = 100 * (1 - row["cost_agent"] / row["cost_baseline_off"])
        row["savings_vs_baseline_pct"] = 100 * (1 - row["cost_agent"] / row["cost_baseline"])
        if tails:
            row["p95_wait_h"] = 3 * row["mean_wait_h"]
            row["tail_mean_wait_h"] = 4 * row["mean_wait_h"]
        rows.append(row)
    return pd.DataFrame(rows)


def test_decomposition_sums_to_savings():
    raw = add_decomposition(grid())
    total = raw["absolute_price_savings_pp"] + raw["absolute_power_savings_pp"]
    assert np.allclose(total, raw["savings_vs_baseline_off_pct"], atol=1e-10)
    assert (raw["absolute_price_savings_pp"] > 0).all()  # agent price below baseline price in the fixture


def _run(*args):
    result = subprocess.run([sys.executable, "analyze_sweep.py", *args], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_grid_and_archived_inputs_agree():
    frame = grid(tails=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for (model, year, train, seed), rows in frame.groupby(["model", "eval_year", "training_seed", "eval_seed"]):
            path = tmp / "analysis" / f"v2_{model}" / f"s{train}_pr{year % 100}_seed{seed}_jobs23" / "eval_main.csv"
            path.parent.mkdir(parents=True)
            rows.drop(columns=["eval_year", "training_seed", "eval_seed"]).to_csv(path, index=False)
        out = _run("--input-dirs", str(tmp / "analysis"), "--jobs", "23", "--out", str(tmp / "a"))
        assert "correlation of mean wait" in out
        for name in ("decomposition.pdf", "service.pdf", "wait_tails.pdf"):
            assert (tmp / "a" / name).stat().st_size > 0, name
        _run("--raw", str(tmp / "a" / "multi_run_tables" / "raw_measurements.csv"), "--out", str(tmp / "b"))
        a = pd.read_csv(tmp / "a" / "multi_run_tables" / "grand_total.csv")
        b = pd.read_csv(tmp / "b" / "multi_run_tables" / "grand_total.csv")
        assert list(a.columns) == list(b.columns)
        assert np.allclose(a.select_dtypes("number"), b.select_dtypes("number"), equal_nan=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
