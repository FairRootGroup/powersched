#!/usr/bin/env python3
"""
Collect the trained runs behind the paper's results into an archive directory (and a .tar.gz of it).

  python cluster/pack_archive.py [--sessions sessions/v2] [--heuristics sessions/heuristics] \
      [--out archive/powersched-v2-runs] [--curricula de,e] \
      [--sweep jobs23=<raw_measurements.csv> --sweep jobs26=... --sweep jobs26_pr22=...]

Per run (<out>/sessions/<run>/, the layout train.py and the evaluation scripts expect):
  models/<weights>/8000000.zip    final checkpoint (8M steps), the one all results use
  models/<weights>/validation.jsonl  validation history during training (monitoring only)
  config.json                     run_v2.sh arguments, reward weights, training years and stage arguments
  eval/*_f101_*.json              evaluations of cluster/eval_final.sh (seeds 101/201/301, 364 days)
  eval/probe/m8000000_*_s{101,201,301}.json  observation ablation
Rule-based controller evaluations go to <out>/heuristics/test<year>/eval/*_f101.json.
Workload sweeps (--sweep NAME=CSV, the per-evaluation table of analyze_sweep.py) go to
<out>/sweeps/<NAME>/raw_measurements.csv, with run paths made relative to the grid's output root.
manifest.csv lists every run with its configuration and the checkpoint's SHA-256.

The paper's numbers then follow from the archive alone (see cluster/archive_README.md, copied into it):
  python analyze_final.py --sessions <out>/sessions
  python analyze_probe.py --sessions <out>/sessions --step 8000000 --seeds 101,201,301
  python analyze_heuristics.py --dir <out>/heuristics --tag f101
  python analyze_sweep.py --raw <out>/sweeps/jobs23/raw_measurements.csv --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re

import pandas as pd
import shutil
import tarfile

SESSION_RE = re.compile(r"^(de|e|paper)(?:_(e\dp\ds\d))?_s(\d)_test(\d{4})$")
STAGE_RE = re.compile(r"\] stage (\w+) \(to iteration (\d+)\): (.*)$")
STEP = 8000000
YEARS = (2023, 2024, 2025)
DEFAULT_WEIGHTS = "e4p4s2"


def weights_of(tag: str) -> dict:
    """e3p3s4 -> efficiency 0.3, price 0.3, job age 0.4 (tenths); idle and drop are 0 in all runs."""
    m = re.fullmatch(r"e(\d)p(\d)s(\d)", tag)
    eff, price, age = (int(x) / 10 for x in m.groups())
    return {"efficiency_weight": eff, "price_weight": price, "idle_weight": 0.0, "job_age_weight": age,
            "drop_weight": 0.0}


def stages_of(curriculum_log: str) -> list[dict]:
    """Stage arguments of the run's last start (a resumed run repeats them unchanged)."""
    stages = {}
    for line in open(curriculum_log):
        m = STAGE_RE.search(line.rstrip("\n"))
        if m:
            stages[m[1]] = {"stage": m[1], "until_iteration": int(m[2]), "arguments": m[3]}
    return sorted(stages.values(), key=lambda s: s["until_iteration"])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def missing_files(session_dir: str) -> list[str]:
    """Files every archived run needs: the final checkpoint and its held-out evaluations at both scales."""
    required = [os.path.join("models", "*", f"{STEP}.zip")]
    required += [os.path.join("eval", f"m{STEP}_x{s}_f101_heldout.json") for s in ("1.0", "1.5")]
    return [r for r in required if not glob.glob(os.path.join(session_dir, r))]


def pack_run(session_dir: str, out_sessions: str) -> dict:
    name = os.path.basename(session_dir)
    curriculum, tag, seed, held_out = SESSION_RE.match(name).groups()
    tag = tag or DEFAULT_WEIGHTS
    (models_dir,) = glob.glob(os.path.join(session_dir, "models", "*"))
    checkpoint = os.path.join(models_dir, f"{STEP}.zip")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(checkpoint)
    dst = os.path.join(out_sessions, name)
    rel_models = os.path.relpath(models_dir, session_dir)
    copy(checkpoint, os.path.join(dst, rel_models, f"{STEP}.zip"))
    copy(os.path.join(models_dir, "validation.jsonl"), os.path.join(dst, rel_models, "validation.jsonl"))

    evals = sorted(glob.glob(os.path.join(session_dir, "eval", f"m{STEP}_x*_f101_*.json")))
    probes = sorted(glob.glob(os.path.join(session_dir, "eval", "probe", f"m{STEP}_*_s[123]01.json")))
    for f in evals + probes:
        copy(f, os.path.join(dst, os.path.relpath(f, session_dir)))

    weights = weights_of(tag)
    config = {
        "run": name,
        "command": f"cluster/run_v2.sh {curriculum} {seed} {held_out} {tag}",
        "curriculum": curriculum,
        "weights": tag,
        **weights,
        "training_seed": int(seed),
        "held_out_year": int(held_out),
        "training_years": [y for y in YEARS if y != int(held_out)],
        "total_steps": STEP,
        "stages": stages_of(os.path.join(session_dir, "curriculum.log")),
    }
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    return {
        "run": name, "curriculum": curriculum, "weights": tag, **weights, "training_seed": int(seed),
        "held_out_year": int(held_out), "training_years": "+".join(map(str, config["training_years"])),
        "command": config["command"], "checkpoint": f"sessions/{name}/{rel_models}/{STEP}.zip",
        "checkpoint_sha256": sha256(checkpoint), "evaluations": len(evals), "probe_evaluations": len(probes),
    }


def pack_sweep(name: str, raw_csv: str, out: str) -> int:
    """Copy one sweep's per-evaluation table; source paths keep only <model dir>/<run dir>/<file>."""
    raw = pd.read_csv(raw_csv)
    if "source_csv" in raw:
        raw["source_csv"] = raw["source_csv"].map(lambda p: "/".join(str(p).split("/")[-3:]))
    dst = os.path.join(out, "sweeps", name, "raw_measurements.csv")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    raw.to_csv(dst, index=False)
    return len(raw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", default="sessions/v2")
    p.add_argument("--heuristics", default="sessions/heuristics")
    p.add_argument("--out", default="archive/powersched-v2-runs")
    p.add_argument("--curricula", default="de,e")
    p.add_argument("--sweep", action="append", default=[], metavar="NAME=CSV",
                   help="workload sweep: name and its raw_measurements.csv (repeat per setting)")
    a = p.parse_args()
    curricula = set(a.curricula.split(","))
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; remove it first")

    # Check the inputs before writing anything, so a failed check leaves no partial archive.
    runs = [sd for sd in sorted(glob.glob(os.path.join(a.sessions, "*")))
            if (m := SESSION_RE.match(os.path.basename(sd))) and m[1] in curricula]
    if not runs:
        raise SystemExit(f"no runs of curricula {a.curricula} in {a.sessions}")
    problems = [f"{os.path.basename(sd)}: missing {f}" for sd in runs for f in missing_files(sd)]
    heuristics = sorted(glob.glob(os.path.join(a.heuristics, "test*", "eval", "*_f101.json")))
    if not heuristics:
        problems.append(f"{a.heuristics}: no rule-based controller results (test*/eval/*_f101.json)")
    sweeps = [item.split("=", 1) for item in a.sweep]
    problems += [f"--sweep {item}: expected NAME=CSV" for item, parts in zip(a.sweep, sweeps) if len(parts) != 2]
    problems += [f"--sweep {name}: missing {path}" for name, path in (x for x in sweeps if len(x) == 2)
                 if not os.path.isfile(path)]
    if problems:
        raise SystemExit("cannot pack the archive:\n  " + "\n  ".join(problems))

    rows = [pack_run(sd, os.path.join(a.out, "sessions")) for sd in runs]
    for f in heuristics:
        copy(f, os.path.join(a.out, "heuristics", os.path.relpath(f, a.heuristics)))

    n_sweep = {name: pack_sweep(name, path, a.out) for name, path in sweeps}

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    readme = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive_README.md")
    shutil.copy(readme, os.path.join(a.out, "README.md"))

    tar_path = a.out.rstrip("/") + ".tar.gz"
    with tarfile.open(tar_path, "w:gz") as t:
        t.add(a.out, arcname=os.path.basename(a.out.rstrip("/")))
    n_eval = sum(r["evaluations"] for r in rows)
    n_probe = sum(r["probe_evaluations"] for r in rows)
    print(f"{len(rows)} runs, {n_eval} evaluation files, {n_probe} probe files -> {a.out}, {tar_path} "
          f"({os.path.getsize(tar_path) / 1e6:.1f} MB)")
    for name, n in n_sweep.items():
        print(f"  sweep {name}: {n} evaluations")


if __name__ == "__main__":
    main()
