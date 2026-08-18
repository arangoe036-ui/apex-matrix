"""Milestone 3d: what one swing is actually worth, in the currency it is charged in.

The sweep's levels are fractions of the expected energy return of a strike
**attempt**, so that figure decides whether a level measures anything at all: a
price above it makes swinging net-negative and Predators simply stop, which is not
a result. The sweep was designed against roughly 3.3, from ``capture_energy``
divided by ~2 strikes per kill at a 9.5% hit rate. This is that number measured
instead of derived, and it comes out lower twice over.

**First correction: the denominator is attempts and the numerator is kills.**
``capture_energy * kills / attempts`` is 2.71 energy on the control arm, not 3.3.
The 3.3 divides by ``strikes per victim`` (1.97), which counts only the strikes
that landed on Prey which died; a swing that wounds a Prey surviving to truncation
is paid for and returns nothing, and ``strikes landed / kill`` is 2.49 rather than
1.97 for exactly that reason.

**Second correction, and it is the larger one: the cap.** ``_apply_damage`` credits
``min(MAX_ENERGY, energy + capture_energy * share)``, so a Predator that kills
while near full loses the overflow. Measured on the control arm, **38 of 88
credited capture-steps end at exactly ``MAX_ENERGY``** and about a fifth of all
nominal capture energy is never banked. The realized return per attempt is
therefore near **2.2 energy**, not 2.71 and not 3.3.

The realized figure is reported as an interval rather than a point, and the
interval is exact. Energy credited on a capped step is ``MAX_ENERGY - e`` where
``e`` is the energy left after that step's physiology drain, and the drain is not
observable from outside the step -- but it is bounded, between resting
(``base_drain - rest_regen``) and sprinting at full effort, so ``e`` is bounded and
the credit with it. Uncapped steps bank their nominal credit exactly.

**The arm is an argument, because the tuning map cites this script for a table it
could not produce.** The map reads the per-level cap and banked figures of the whole
``capture_energy`` dial out of here, and :data:`RUNS` was hardcoded to the Milestone
3d control arm -- so the command the map quoted reproduced one column of four.
``--parameter`` walks every level of a tuning-map dial and ``--runs`` takes seed
directories directly; the default is still the control arm, so the figures already
on the record are unchanged.

Run: ``python -m scripts.m3d_swing_value`` for the M3d control arm, or
``python -m scripts.m3d_swing_value --parameter capture`` for every level of one
dial.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from scripts.m3d_cost_sweep import PARAMETERS, SEEDS
from scripts.viewer_behaviour_probe import EVAL_SEEDS, build_env
from src.envs.core_env import DT, FRAME_SKIP
from src.envs.observation import MAX_ENERGY, PREDATOR
from src.visualization.run_loader import load_team_policies
from src.visualization.viewer_state import detect_strikes

RUNS = (
    "runs/m3d_cost_c000/seed0",
    "runs/m3d_cost_c000/seed1",
    "runs/m3d_cost_c000/seed2",
)


def drain_bounds(metabolism) -> tuple[float, float]:
    """Return the least and most energy one decision step can burn."""
    resting = metabolism.base_drain - metabolism.rest_regen
    sprinting = metabolism.base_drain + metabolism.move_drain + metabolism.sprint_drain
    return resting * FRAME_SKIP * DT, sprinting * FRAME_SKIP * DT


def measure(run: str) -> dict[str, float]:
    """Return one run's attempts, kills, nominal and realized capture energy."""
    policies = load_team_policies(run)
    torch.manual_seed(0)
    env = build_env(run)
    metabolism = env.metabolism
    least, most = drain_bounds(metabolism)
    counts = {
        "attempts": 0.0,
        "kills": 0.0,
        "credited": 0.0,
        "capped": 0.0,
        "nominal": 0.0,
        "realized_low": 0.0,
        "realized_high": 0.0,
    }
    for seed in EVAL_SEEDS:
        observations, _ = env.reset(seed=seed)
        world = env.world
        while env.agents:
            live = set(env.agents)
            actions = {}
            for team, policy in policies.items():
                subset = {
                    key: value
                    for key, value in observations.items()
                    if key in live and key.startswith(team)
                }
                actions.update(
                    policy.act_from_observations(subset, deterministic=False)
                )
            before = world.energy.copy()
            observations, _, _, _, infos = env.step(actions)
            # Resolved swings, read off the arena's own cooldown the same way the
            # behaviour probe reads them, rather than off the trigger channel --
            # which would also count the pulls that fired nothing.
            counts["attempts"] += float(len(detect_strikes(world, infos)))
            for agent_id, info in infos.items():
                counts["kills"] += float(info["captures"])
                share = float(info["capture_credit"])
                if not agent_id.startswith(PREDATOR) or share <= 0.0:
                    continue
                row = world.agent_index[agent_id]
                nominal = metabolism.capture_energy * share
                counts["credited"] += 1.0
                counts["nominal"] += nominal
                if float(world.energy[row]) < MAX_ENERGY - 1e-6:
                    counts["realized_low"] += nominal
                    counts["realized_high"] += nominal
                    continue
                counts["capped"] += 1.0
                # Capped: the credit is MAX_ENERGY - e, and e = pre - drain lies in
                # [pre - most, pre - least].
                pre = float(before[row])
                counts["realized_low"] += max(0.0, MAX_ENERGY - pre + least)
                counts["realized_high"] += min(nominal, MAX_ENERGY - pre + most)
    env.close()
    return counts


def report(label: str, runs: tuple[str, ...]) -> None:
    """Print one arm's swing value and cap accounting, per seed and pooled."""
    per_seed = [measure(run) for run in runs]
    pooled = {
        key: float(np.sum([counts[key] for counts in per_seed])) for key in per_seed[0]
    }

    header = f"{'':24s}" + "".join(f"{f'seed{i}':>12s}" for i in range(len(per_seed)))
    print()
    print(f"=== {label}: {', '.join(runs)} ===")
    print(f"{header}{'pooled':>12s}")
    rows = (
        ("resolved attempts", "attempts"),
        ("kills", "kills"),
        ("credited capture-steps", "credited"),
        ("of those, capped", "capped"),
        ("nominal capture energy", "nominal"),
        ("realized, lower bound", "realized_low"),
        ("realized, upper bound", "realized_high"),
    )
    for row, key in rows:
        values = "".join(f"{counts[key]:12.2f}" for counts in per_seed)
        print(f"{row:24s}{values}{pooled[key]:12.2f}")

    print()
    labelled = [(f"seed{index}", counts) for index, counts in enumerate(per_seed)]
    labelled.append(("pooled", pooled))
    for who, counts in labelled:
        attempts = max(counts["attempts"], 1.0)
        print(
            f"  {who:7s} nominal EV/attempt {counts['nominal'] / attempts:6.3f}   "
            f"realized {counts['realized_low'] / attempts:6.3f} to "
            f"{counts['realized_high'] / attempts:6.3f}   "
            f"banked {counts['realized_low'] / max(counts['nominal'], 1.0):.1%} to "
            f"{counts['realized_high'] / max(counts['nominal'], 1.0):.1%} of nominal"
        )
    # Per *kill* rather than per attempt, because that is the figure the break-even
    # arithmetic elsewhere divides by: the shares of one kill sum to 1, so nominal
    # energy per kill is ``capture_energy`` exactly and the banked figure beside it is
    # what a kill is really worth on this arm.
    print()
    for who, counts in labelled:
        kills = max(counts["kills"], 1.0)
        credited = max(counts["credited"], 1.0)
        print(
            f"  {who:7s} per kill: nominal {counts['nominal'] / kills:6.2f}   "
            f"banked {counts['realized_low'] / kills:6.2f} to "
            f"{counts['realized_high'] / kills:6.2f} energy   "
            f"{counts['capped'] / credited:.0%} of {credited:.0f} credited "
            "capture-steps ended on the cap"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the swing-value measurement."""
    parser = argparse.ArgumentParser(
        description="Measure what one swing is worth, nominally and after the cap."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--parameter",
        choices=sorted(PARAMETERS),
        help="Report every level of one tuning-map dial, with the per-level cap and "
        "the banked table for that dial.",
    )
    group.add_argument(
        "--runs",
        nargs="+",
        help="Seed directories of one arm. Defaults to the Milestone 3d control arm, "
        "which is configs/default.yaml itself.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the nominal and realized value of a swing, per seed and pooled."""
    arguments = build_arg_parser().parse_args(argv)
    if arguments.parameter:
        parameter = PARAMETERS[arguments.parameter]
        for values in parameter.levels:
            runs = tuple(f"{parameter.run_dir(values)}/seed{seed}" for seed in SEEDS)
            report(f"{parameter.key} {parameter.tag(values)}", runs)
        return 0
    report("m3d control arm (configs/default.yaml)", tuple(arguments.runs or RUNS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
