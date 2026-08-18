"""Aggregate Milestone 2 run summaries across seeds.

Reads every ``runs/<experiment>/seed*/summary.json`` for the across-seed table
and every ``runs/<experiment>/seed*/eval.csv`` for the paired statistic. Nothing
here invents a number: the marginal columns come from the summaries the training
runs wrote, and the paired columns are recomputed from the per-episode evaluation
records, so neither can disagree with the raw data.

The comparison that matters is ``untrained -> final`` on the **paired**
evaluation set: both columns are the same held-out arena layouts (seed band
900000+, ``training.eval_episodes`` of them), so the only thing that differs
between them is the policy. Because it is paired, the defensible spread is the
SEM of the per-layout *differences*, not either column's marginal SEM -- the two
columns share their layout-difficulty variance and a marginal SEM double-counts
it. ``paired_delta`` below reports the difference statistic.

The training-window columns are noisier -- ``window_iterations`` iterations of
``episodes_per_iteration`` episodes each, 50 episodes at the shipped settings, on
layouts the policy trained on -- and are reported alongside rather than instead.

Run with ``python -m src.algorithms.report``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.envs.observation import PREDATOR, PREY

TEAMS = (PREDATOR, PREY)
UNTRAINED_PHASE = "baseline_untrained_policy"
TRAINED_PHASE = "final_eval"


def load_experiment(directory: Path) -> list[dict[str, Any]]:
    """Return every seed's summary for one experiment, in seed order."""
    summaries = []
    for path in sorted(directory.glob("seed*/summary.json")):
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return sorted(summaries, key=lambda summary: summary["seed"])


def load_eval_episodes(path: Path) -> dict[str, dict[int, dict[str, float]]]:
    """Read one run's ``eval.csv`` into ``{phase: {layout_seed: row}}``."""
    phases: dict[str, dict[int, dict[str, float]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = {key: float(value) for key, value in row.items() if key != "phase"}
            phases.setdefault(row["phase"], {})[int(record["layout_seed"])] = record
    return phases


def paired_delta(path: Path, column: str) -> tuple[float, float, int]:
    """Return ``(mean, SEM, n)`` of the per-layout untrained -> trained change.

    The two phases are matched on ``layout_seed``, which is what makes the
    statistic paired. A layout present in one phase and not the other is a
    corrupt record rather than something to average around, so it raises.
    """
    phases = load_eval_episodes(path)
    before, after = phases[UNTRAINED_PHASE], phases[TRAINED_PHASE]
    if set(before) != set(after):
        raise ValueError(f"{path}: evaluation phases do not share their layouts")
    differences = np.array(
        [after[seed][column] - before[seed][column] for seed in sorted(before)],
        dtype=np.float64,
    )
    count = int(differences.size)
    sem = float(differences.std(ddof=1) / np.sqrt(count)) if count > 1 else float("nan")
    return float(differences.mean()), sem, count


def _spread(values: list[float]) -> str:
    """Format mean, sample standard deviation and range across seeds."""
    array = np.asarray(values, dtype=np.float64)
    deviation = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return (
        f"{array.mean():8.3f} +/- {deviation:6.3f} "
        f"[{array.min():7.3f}, {array.max():7.3f}]"
    )


def report(runs_root: Path) -> None:
    """Print the across-seed table for every experiment under ``runs_root``."""
    experiments = sorted(
        path
        for path in runs_root.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    for directory in experiments:
        summaries = load_experiment(directory)
        if not summaries:
            continue
        seeds = [summary["seed"] for summary in summaries]
        trained = [
            team
            for team in TEAMS
            if summaries[0]["config"]["training"][
                f"train_{'predators' if team == PREDATOR else 'prey'}"
            ]
        ]
        print(f"\n=== {directory.name} ===")
        print(
            f"seeds {seeds}"
            f"  iterations {summaries[0]['config']['training']['iterations']}"
            f"  lr {summaries[0]['config']['ppo']['learning_rate']}"
            f"  env steps/seed {summaries[0]['env_steps']}"
        )
        print(f"trained: {trained or ['none']}")
        print(
            f"peak VRAM/process "
            f"{max(s['peak_vram_bytes'] for s in summaries) / 1e6:.1f} MB"
            f"   wall {max(s['wall_time_s'] for s in summaries):.0f}s"
        )
        for team in TEAMS:
            mark = "TRAINED" if team in trained else "frozen "
            key = f"{team}_return"
            print(f"  {team:8s} [{mark}] episode return, per agent")
            for label, block in (
                ("uniform random  ", "baseline_uniform_random"),
                ("untrained policy", "baseline_untrained_policy"),
                ("after training  ", "final_eval"),
            ):
                values = [summary[block][key] for summary in summaries]
                print(f"    {label} {_spread(values)}")
            gain = [
                summary["final_eval"][key] - summary["baseline_untrained_policy"][key]
                for summary in summaries
            ]
            print(f"    change vs untrained  {_spread(gain)}")
            for summary in summaries:
                eval_path = directory / f"seed{summary['seed']}" / "eval.csv"
                if not eval_path.exists():
                    continue
                mean, sem, count = paired_delta(eval_path, key)
                print(
                    f"      seed{summary['seed']} paired per-layout delta "
                    f"{mean:8.3f} +/- {sem:6.3f} sem  (n={count} layouts, "
                    f"{count - 1} d.o.f.)"
                )
        # The balance block. Deaths are split by cause and by team because a run
        # in which Prey mostly starve and one in which Prey are mostly eaten give
        # the same total death count and have nothing else in common, so which way
        # the ecosystem tips cannot be read off one number. Keys absent from a
        # summary belong to a run that predates the metric and are skipped rather
        # than reported as zero.
        for label, key in (
            ("episode length     ", "episode_length"),
            ("captures/episode   ", "captures"),
            ("strikes landed/ep  ", "strikes_landed"),
            ("grazes/episode     ", "grazes"),
            ("pred starvations/ep", f"{PREDATOR}_starvations"),
            ("prey starvations/ep", f"{PREY}_starvations"),
            ("pred survivors     ", f"{PREDATOR}_survivors"),
            ("prey survivors     ", f"{PREY}_survivors"),
            # Per surviving agent, not per roster slot; nan when a team had none.
            ("pred survivor E    ", f"{PREDATOR}_survivor_energy"),
            ("prey survivor E    ", f"{PREY}_survivor_energy"),
        ):
            for block, mark in (
                ("baseline_untrained_policy", "untrained"),
                ("final_eval", "trained  "),
            ):
                values = [summary[block].get(key) for summary in summaries]
                if any(value is None for value in values):
                    continue
                print(f"  {label} {mark} {_spread(values)}")
        window = summaries[0]["window_iterations"]
        for team in TEAMS:
            key = f"{team}_return"
            first = [summary["first_window"][key] for summary in summaries]
            last = [summary["last_window"][key] for summary in summaries]
            print(f"  {team:8s} training window (first/last {window} iterations)")
            print(f"    first {_spread(first)}")
            print(f"    last  {_spread(last)}")


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="runs", help="Directory holding runs.")
    arguments = parser.parse_args(argv)
    report(Path(arguments.runs_root))


if __name__ == "__main__":
    main()
