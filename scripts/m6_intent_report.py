"""Milestone 6: can Predators coordinate once they can read where a teammate is going?

Six mechanisms have failed to produce packing -- a proximity reward, damage sharing,
visible wounds, a priced swing, a chase asymmetry and concealment -- and yet in the
fast+hide arm the Predators look like they are *trying* to coordinate and are bad at
it. This is the seventh mechanism and the first instrument that could see the attempt.

**Two premises, and this project has proceeded from false ones twice running.**
:func:`premise` measures both in the arena instead of quoting them:

1. *A neighbour slot carries no motion.* It carried ``[distance, bearing, health]``:
   where a teammate stands and how hurt it is. Perturbing a teammate's velocity moved
   **zero** floats of an observer's 120.
2. *The critic has had motion all along.* ``build_global_state`` carries
   ``[x, y, vx, vy, alive, is_predator, health]`` per roster slot, so the same
   perturbation moves exactly two cells of the centralized state. The value function
   could see two Predators converging while no actor was equipped to do it.

**Why the report reads its Milestone 5 numbers out of a frozen module.** M6.1 widens the
observation to 136, which makes every 120-wide checkpoint unloadable --
``runs/m5_hare_*``
and the reference arm ``runs/m3d_cost_c000`` included, by design and with no shim. Their
figures therefore had to be measured **before** the width changed, and they were:
``python -m scripts.m6_intent_report --freeze`` wrote ``scripts/m6_frozen_m5.py`` at the
M5 head, and this report cites it. Nothing in it can be re-derived today, which is why
the module records the observation width and the metric constants it was measured under
and :func:`check_frozen` refuses to compare across a change in either.

**The encirclement measure is the deliverable, not a side table.** Every coordination
column this project owns is a function of damage, so two Predators herding a Prey
between
them without landing a hit read as no coordination at all. The angular spread of
Predator
bearings around a shared Prey needs no hit to fire, and it is reported against two
nulls:
the uniform-random policy on the same layouts, and the isotropic geometry of the arena
itself.

Run: ``python -m scripts.m6_intent_report`` once the arms are trained, or
``python -m scripts.m6_intent_report --premise`` for the two readings above alone.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from pprint import pformat

import numpy as np
import torch

from scripts.m3d_cost_report import CONTROL_DRAWS
from scripts.m3d_cost_sweep import PARAMETERS, SEEDS, check_reference_arm
from scripts.m4_time_report import control_by_draw
from scripts.m5_hare_report import MIN_VICTIMS
from scripts.tuning_report import direction, read_level
from scripts.viewer_behaviour_probe import (
    ENCIRCLE_RADIUS,
    EVAL_SEEDS,
    WIDE_SPREAD_DEG,
    build_env,
    uniform_encirclement_reference,
)
from src.envs import observation as obs
from src.envs.core_env import ApexMatrixEnv
from src.visualization.run_loader import load_team_policies

HARE = PARAMETERS["hare"]
INTENT = PARAMETERS["intent"]
FROZEN_MODULE = Path("scripts/m6_frozen_m5.py")
# The Milestone 5 arms this experiment compares against, and the only ones the freeze
# needs: ``ref`` is the reference arm at the shared ceiling, ``fast`` is the speed pair.
# ``fasthide`` and ``hide`` are frozen too, at no extra cost, because they are the arms
# where the near-coordination was seen and their encirclement is the direct test of
# what was seen.
FROZEN_TAGS = ("ref", "fast", "fasthide", "hide")
# Each intent arm and the Milestone 5 arm it differs from in exactly one thing: whether
# a
# Predator can read a teammate's motion. Fixed here rather than chosen after reading.
COMPARISONS = (
    ("default arena", "intent", "ref"),
    ("prey 1.25x", "intent_fast", "fast"),
)
ENCIRCLEMENT = (
    "encircle spread deg",
    "share of pairs >90 deg",
    "encircled prey frac",
    "preds per encircled prey",
    "2+ preds alive frac",
    "encircle pairs",
)
JOINT = (
    "killers/kill (cyc)",
    "share of victims 2+",
    "multi-killer victims",
    "victims",
    "killers/kill (raw)",
)
CONTEXT = ("kills/200 steps", "pred speed m/s", "prey speed m/s", "pred-pred sep m")


def _motion_slots() -> np.ndarray:
    """Return the observation indices of the neighbour motion channels.

    Empty before Milestone 6.1, which is what makes :func:`premise` runnable on both
    sides of the width change: the premise is that these indices did not exist.
    """
    if obs.NEIGHBOR_FIELDS < 5:
        return np.zeros(0, dtype=np.int64)
    density = obs.SELF_STATE_DIM + obs.RAYCAST_DIM
    slots = density + obs.NEIGHBOR_FIELDS * np.arange(2 * obs.NEIGHBORS_PER_TEAM)
    return np.concatenate([slots + 3, slots + 4])


def premise() -> dict[str, float]:
    """Measure both premises in the arena, rather than quoting them.

    One teammate's velocity is negated and offset; **nothing else in the world moves**,
    positions least of all, so the neighbour ranking, every raycast and every other
    agent's row are untouched. What is then counted is how many floats of the observer's
    own observation changed, and how many cells of the centralized critic state did.

    Read the two numbers together. Before Milestone 6.1 they were 0 and 2: the value
    function could tell that a teammate was closing while the policy that had to act on
    it could not, so the critic could credit a behaviour no actor was equipped to
    perform. That asymmetry is the defect this milestone exists to remove, and it is
    measured here at both observation paths -- the batched one the arena runs and the
    reference builder -- because a channel added to one and not the other is a class of
    defect this project has already paid for once.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=64)
    environment.reset(seed=0)
    world = environment.world
    rng = np.random.default_rng(0)
    world.velocities[:] = rng.uniform(-6.0, 6.0, size=world.velocities.shape).astype(
        np.float32
    )
    agents = list(environment.agents)
    observer, neighbour = "predator_0", "predator_1"
    before = {
        "reference": obs.build_observation(observer, world).copy(),
        "batched": obs.build_observations(world, agents)[observer].copy(),
    }
    before_state = obs.build_global_state(world).copy()

    row = world.agent_index[neighbour]
    world.velocities[row] = 3.0 - world.velocities[row]
    after = {
        "reference": obs.build_observation(observer, world),
        "batched": obs.build_observations(world, agents)[observer],
    }
    after_state = obs.build_global_state(world)

    moved = {
        path: np.flatnonzero(before[path] != after[path])
        for path in ("reference", "batched")
    }
    assert np.array_equal(moved["reference"], moved["batched"]), (
        "the two observation paths disagree about which floats a teammate's motion "
        f"moves: {moved['reference']} against {moved['batched']}"
    )
    motion = _motion_slots()
    changed = moved["batched"]
    outside = np.setdiff1d(changed, motion)
    state_cells = np.flatnonzero(before_state != after_state)
    return {
        "observation floats moved": float(changed.size),
        "of them in a motion channel": float(np.intersect1d(changed, motion).size),
        "outside the motion channels": float(outside.size),
        "motion channels in the block": float(motion.size),
        "critic cells moved": float(state_cells.size),
        "observation width": float(obs.OBS_DIM),
        "fields per neighbour": float(obs.NEIGHBOR_FIELDS),
    }


def print_premise(reading: dict[str, float]) -> None:
    """Print the two premise readings and say which arena they were taken in."""
    print("=== the premises, measured in the arena and not quoted ===")
    print(
        "  One teammate's velocity is negated; no position, no other agent and no "
        "geometry moves. Counted: floats of the observer's own observation that "
        "changed, and cells of the centralized critic state that changed."
    )
    for key, value in reading.items():
        print(f"  {key:32s}{value:10.0f}")
    if reading["motion channels in the block"] == 0.0:
        print(
            "  Both premises HOLD as stated: the neighbour block is "
            "velocity-blind at every one of its "
            f"{reading['observation width']:.0f} floats, while the critic reads the "
            "same motion in 2 cells. A still photograph for the policy, a film for "
            "the value function."
        )
    else:
        print(
            "  The block now reads motion: "
            f"{reading['of them in a motion channel']:.0f} of the "
            f"{reading['observation floats moved']:.0f} floats that moved are motion "
            "channels, and "
            f"{reading['outside the motion channels']:.0f} lie outside them -- which "
            "must be zero, because distance, bearing and health cannot depend on a "
            "velocity. The critic still moves in exactly "
            f"{reading['critic cells moved']:.0f} cells, so the asymmetry is closed "
            "rather than merely relabelled."
        )


def frozen_payload() -> dict:
    """Measure every Milestone 5 arm and return it with the provenance of the reading.

    Called once, at the M5 head, while ``runs/m5_hare_*`` and ``runs/m3d_cost_c000`` can
    still be loaded. Everything the M6 comparison needs has to be in here, because after
    the width changes there is no way to obtain any of it again: the per-seed
    behavioural
    readings, the pooled ones, the uniform-random control measured on the same layouts,
    and the ecosystem columns from each run's own ``summary.json``.
    """
    check_reference_arm()
    arms: dict[str, dict] = {}
    for values in HARE.levels:
        tag = HARE.tag(values)
        if tag not in FROZEN_TAGS:
            continue
        level = read_level(HARE, values, True)
        level["tag"] = tag
        level["values"] = list(values)
        arms[tag] = level
    return {
        # Provenance, and it is load-bearing rather than decorative: these figures are
        # only comparable with a live arm if the metric is unchanged, and only
        # *unrepeatable* because the width is not.
        "observation width": obs.OBS_DIM,
        "fields per neighbour": obs.NEIGHBOR_FIELDS,
        "encircle radius": float(ENCIRCLE_RADIUS),
        "wide spread deg": float(WIDE_SPREAD_DEG),
        "eval layouts": len(list(EVAL_SEEDS)),
        "control draws": CONTROL_DRAWS,
        "seeds": list(SEEDS),
        "geometric null": uniform_encirclement_reference(
            f"{HARE.run_dir(HARE.levels[0])}/seed{SEEDS[0]}"
        ),
        "arms": arms,
    }


FROZEN_HEADER = [
    '"""Milestone 5\'s arms, measured before Milestone 6.1 retired their checkpoints.',
    "",
    "GENERATED by ``python -m scripts.m6_intent_report --freeze``. Do not edit by hand",
    "and do not regenerate: M6.1 widened the observation from 120 floats to 136,",
    "so every"
    "checkpoint under ``runs/m5_hare_*`` and ``runs/m3d_cost_c000`` is now refused",
    "by name by ``run_loader._check_widths`` and **none of these numbers can be",
    "produced again**.",
    "They are the reference column of ``scripts/m6_intent_report``.",
    "",
    "``observation width`` and ``fields per neighbour`` record the arena the",
    "figures were",
    "taken in. ``encircle radius`` and ``wide spread deg`` record the instrument, so a",
    "later change to either is caught by ``m6_intent_report.check_frozen`` rather than",
    "quietly comparing two different quantities under one name.",
    '"""',
    "",
]


def write_frozen(payload: dict) -> None:
    """Write the frozen payload as a Python module, then format it with black."""
    body = "\n".join(FROZEN_HEADER)
    body += "\n" + "FROZEN = " + pformat(payload, width=88, sort_dicts=True)
    body += "\n"
    FROZEN_MODULE.write_text(body, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "black", str(FROZEN_MODULE)], check=True)
    print(f"wrote {FROZEN_MODULE} at observation width {payload['observation width']}")


def check_frozen(frozen: dict) -> None:
    """Refuse a comparison across a change in the metric, and explain the width gap.

    The frozen arms were measured at another observation width -- that is the point of
    them -- but they must have been measured with the same *instrument*. A radius or a
    threshold changed since the freeze would make the reference column a different
    quantity wearing the same name, which is the failure this project has already made
    twice on ``killers per kill`` and on ``P(fire | prey in wedge)``.
    """
    for key, live in (
        ("encircle radius", float(ENCIRCLE_RADIUS)),
        ("wide spread deg", float(WIDE_SPREAD_DEG)),
        ("eval layouts", len(list(EVAL_SEEDS))),
        ("control draws", CONTROL_DRAWS),
    ):
        assert frozen[key] == live, (
            f"the frozen Milestone 5 figures were measured with "
            f"{key}={frozen[key]} and "
            f"this build measures {live}: the reference column and the live column are "
            "not the same quantity, and nothing in runs/ can be re-measured to fix it"
        )
    assert frozen["seeds"] == list(SEEDS), frozen["seeds"]


def sensory_pass(level: dict) -> dict[str, float]:
    """Step one arm's own policies through the held-out layouts and read its sensors.

    The saturation audit every new channel gets, and it is the third time this project
    has asked the question: an earlier velocity channel was normalized by the wrong
    ceiling, and Milestone 5 re-measured the fixed version rather than asserting it.
    The two new
    channels are divided by the exact supremum of the relative speed the pair can reach,
    so the peak must sit strictly inside 1.0 and the count at the clip must be zero --
    and it must not be *vacuously* small either, which is what the peak column is for. A
    normalizer ten times too large never clips and throws the channel away.
    """
    slots = _motion_slots()
    closing = slots[: slots.size // 2]
    crossing = slots[slots.size // 2 :]
    worst = {"closing": 0.0, "crossing": 0.0, "self velocity": 0.0}
    clipped = 0
    samples = 0
    # The ablation groups, all of them eight floats wide so the comparison is between
    # equal-sized holes in the observation. ``motion`` is the pair this milestone added,
    # and the other two are channels whose value is not in question: the neighbour
    # distances a Predator has always chased on, and the health field Milestone 3c added
    # to make a wound visible.
    density = obs.SELF_STATE_DIM + obs.RAYCAST_DIM
    fields = obs.NEIGHBOR_FIELDS * np.arange(2 * obs.NEIGHBORS_PER_TEAM)
    groups = {
        "motion": slots,
        "distance": density + fields,
        "health": density + fields + 2,
    }
    sensitivity = {name: 0.0 for name in groups}
    ablated_steps = 0
    for run in level["runs"]:
        policies = load_team_policies(run)
        torch.manual_seed(0)
        environment = build_env(run)
        for seed in EVAL_SEEDS:
            observations, _ = environment.reset(seed=seed)
            while environment.agents:
                live = set(environment.agents)
                actions: dict[str, np.ndarray] = {}
                for team, policy in policies.items():
                    subset = {
                        key: value
                        for key, value in observations.items()
                        if key in live and key.startswith(team)
                    }
                    actions.update(
                        policy.act_from_observations(subset, deterministic=False)
                    )
                sensitivity, ablated_steps = _accumulate_sensitivity(
                    policies["predator"],
                    {
                        key: value
                        for key, value in observations.items()
                        if key in live and key.startswith("predator")
                    },
                    groups,
                    sensitivity,
                    ablated_steps,
                )
                observations, _, _, _, _ = environment.step(actions)
                for vector in observations.values():
                    for name, block in (
                        ("closing", vector[closing]),
                        ("crossing", vector[crossing]),
                        ("self velocity", vector[:2]),
                    ):
                        reading = float(np.abs(block).max())
                        worst[name] = max(worst[name], reading)
                        clipped += int(reading >= 1.0)
                    samples += 1
        environment.close()
    reading = {
        "peak |closing|": worst["closing"],
        "peak |crossing|": worst["crossing"],
        "peak |self velocity|": worst["self velocity"],
        "channels at the clip": float(clipped),
        "agent-steps read": float(samples),
    }
    for name in groups:
        reading[f"d|action| without {name}"] = sensitivity[name] / max(ablated_steps, 1)
    return reading


def _accumulate_sensitivity(
    policy,
    observations: dict[str, np.ndarray],
    groups: dict[str, np.ndarray],
    totals: dict[str, float],
    steps: int,
) -> tuple[dict[str, float], int]:
    """Add this step's action sensitivity to each ablated channel group.

    **The reading that separates "the policy ignored the channel" from "the policy used
    it and coordination still did not appear".** Milestone 3b's proximity reward was
    reported as a failure for a year before anyone measured whether it had fired at all;
    Milestone 5 would not report the hiding trait without counting the beams it actually
    removed. This is the same question asked of an observation channel: hold the arena
    fixed, blank the eight closing and eight crossing floats, and put the *same*
    observation back through the *same* trained network. The mean absolute change in the
    deterministic action it commands is how much that network's behaviour rests on those
    channels.

    It is reported beside two ablations of the same width whose value is not in question
    -- the neighbour distances and the health field -- because a number like 0.02 means
    nothing on its own and everything beside 0.20.
    """
    if not observations:
        return totals, steps
    with torch.no_grad():
        base = policy.act_from_observations(observations, deterministic=True)
        for name, columns in groups.items():
            ablated = {}
            for agent_id, vector in observations.items():
                copy = vector.copy()
                copy[columns] = 0.0
                ablated[agent_id] = copy
            moved = policy.act_from_observations(ablated, deterministic=True)
            totals[name] += float(
                np.mean(
                    [
                        np.abs(moved[agent_id] - base[agent_id]).mean()
                        for agent_id in observations
                    ]
                )
            )
    return totals, steps + 1


def encirclement(levels: dict[str, dict], frozen: dict) -> None:
    """Print encirclement per arm against its own random control and the geometry.

    Three columns and none of them is optional. The **random control** is re-measured at
    every arm on the same layouts, because a uniform-random Predator team has its own
    rate of standing on opposite sides of a Prey by coincidence -- and it is *high*,
    which is the finding that makes this column worth having at all. The **geometric
    null** is the arena's own isotropic value: two independent uniform bearings separate
    by 90 degrees, and the shipped 80 m arena pulls that down because a Prey against a
    wall can only be approached from one side. The **control spread** across five draws
    is what the discriminator compares the gap against, since "above its control" cannot
    be settled by one control number.
    """
    print()
    print(f"=== encirclement inside {ENCIRCLE_RADIUS:.0f} m, no hit required ===")
    geometric = frozen["geometric null"]
    print(
        f"  geometric null for this arena: spread "
        f"{geometric['encircle spread deg']:.2f} deg, share >"
        f"{WIDE_SPREAD_DEG:.0f} deg {geometric['share of pairs >90 deg']:.4f} over "
        f"{geometric['pairs']:.0f} uniform pair-observations. Isotropic would be "
        "exactly "
        "90.00 and 0.5000; the walls account for the difference."
    )
    print(
        f"{'arm':>12}{'width':>7}{'spread deg':>12}{'per seed':>26}{'ctrl':>8}"
        f"{'ctrl spread':>12}{'gap':>8}{'beats spread':>14}{'>90 share':>11}"
        f"{'ctrl':>7}{'ctrl spread':>12}{'gap':>9}{'beats spread':>14}"
        f"{'encircled':>11}{'ctrl':>7}{'pairs':>8}"
    )
    for label, live, reference in COMPARISONS:
        for tag, level, width in (
            (reference, frozen["arms"][reference], frozen["observation width"]),
            (live, levels.get(live), obs.OBS_DIM),
        ):
            if level is None:
                continue
            pooled = level["behaviour pooled"]
            control = level["behaviour control"]
            draws = level.get("control draws by encirclement", [])
            spread = float(np.ptp(draws)) if draws else float("nan")
            gap = pooled["encircle spread deg"] - control["encircle spread deg"]
            per_seed = "  ".join(
                f"{reading['encircle spread deg']:7.2f}"
                for reading in level["behaviour"]
            )
            beats = "n/a" if not draws else str(gap > spread)
            wide_draws = level.get("control draws by wide share", [])
            wide_spread = float(np.ptp(wide_draws)) if wide_draws else float("nan")
            wide_gap = (
                pooled["share of pairs >90 deg"] - control["share of pairs >90 deg"]
            )
            wide_beats = "n/a" if not wide_draws else str(wide_gap > wide_spread)
            print(
                f"{tag:>12}{width:7.0f}{pooled['encircle spread deg']:12.2f}"
                f"{per_seed:>26}{control['encircle spread deg']:8.2f}{spread:12.2f}"
                f"{gap:+8.2f}{beats:>14}{pooled['share of pairs >90 deg']:11.4f}"
                f"{control['share of pairs >90 deg']:7.3f}{wide_spread:12.4f}"
                f"{wide_gap:+9.4f}{wide_beats:>14}"
                f"{pooled['encircled prey frac']:11.4f}"
                f"{control['encircled prey frac']:7.3f}"
                f"{pooled['encircle pairs']:8.0f}"
            )
        print(
            f"    ^ {label}: the arm above is Milestone 5, the one below reads motion"
        )


def control_cross_check(levels: dict[str, dict], frozen: dict) -> None:
    """Assert each live random control reproduces its frozen partner's, bit for bit.

    **The one cross-check available across the width change, and it is exact.** A
    uniform-random policy ignores the observation entirely, so widening the observation
    cannot touch it: each intent arm shares its Milestone 5 partner's arena, its
    held-out layouts and its five action draws, which makes the two controls the same
    twelve episodes computed twice, once at 120 floats and once at 136. Every column
    must agree to the last bit.

    That is worth asserting rather than admiring. If the controls disagree, then either
    the arenas are not the pair they are filed as -- which would make the whole
    comparison a two-variable one -- or the encirclement instrument moved since the
    freeze, which would make the reference column a different quantity under the same
    name. Neither would be visible in any other column, because the treatment arm has
    nothing to be compared against but this.
    """
    print()
    print("=== the random control, re-measured at 136 against the frozen 120 ===")
    for label, live, reference in COMPARISONS:
        if live not in levels:
            continue
        here = levels[live]["behaviour control"]
        there = frozen["arms"][reference]["behaviour control"]
        for key in ENCIRCLEMENT + JOINT + CONTEXT:
            assert here[key] == there[key], (
                f"the random control of {live} does not reproduce {reference}'s on "
                f"{key!r}: {here[key]!r} against {there[key]!r}. Either the two "
                "arms are not the same arena, or the instrument moved since the "
                "freeze"
            )
        print(
            f"  {label:>14}  {live} against frozen {reference}: every column in "
            f"{len(ENCIRCLEMENT + JOINT + CONTEXT)} identical to the last bit, e.g. "
            f"encirclement {here['encircle spread deg']!r} over "
            f"{here['encircle pairs']:.0f} pairs"
        )
    print(
        "  A uniform-random policy cannot read the channel this milestone added, so "
        "its control is the one quantity that MUST be unchanged by the width. "
        "Anything else here would mean the arms are not the pair they are filed as."
    )


def joint_kills(levels: dict[str, dict], frozen: dict) -> None:
    """Print the joint-kill share per arm, with its victim count and its chance floor.

    The other half of the discriminator, and the half six previous mechanisms have
    failed on. It is a share of **damage** events, so it cannot see herding at all --
    which is why the encirclement table above exists -- but it is the column every
    earlier arm is on the record in, so a rise here is directly comparable with six
    failures.

    ``DEGENERATE`` below :data:`MIN_VICTIMS` pooled victims is Milestone 5's gate, not a
    third verdict to argue around: the share is then a ratio of small integers and one
    more co-attacked kill moves it by 1/victims.
    """
    print()
    print("=== the joint-kill share, the column six mechanisms have failed on ===")
    print(
        f"{'arm':>12}{'killers/kill cyc':>18}{'per seed':>26}{'ctrl':>7}"
        f"{'victims':>9}{'2+ killers':>11}{'share 2+':>10}{'ctrl':>7}"
        f"{'1 kill moves':>13}{'raw':>7}{'verdict':>10}"
    )
    for label, live, reference in COMPARISONS:
        for tag, level in (
            (reference, frozen["arms"][reference]),
            (live, levels.get(live)),
        ):
            if level is None:
                continue
            pooled = level["behaviour pooled"]
            control = level["behaviour control"]
            victims = pooled["victims"]
            per_seed = "  ".join(
                f"{reading['killers/kill (cyc)']:.3f}" for reading in level["behaviour"]
            )
            verdict = "DEGENERATE" if victims < MIN_VICTIMS else ""
            print(
                f"{tag:>12}{pooled['killers/kill (cyc)']:18.4f}{per_seed:>26}"
                f"{control['killers/kill (cyc)']:7.3f}{victims:9.0f}"
                f"{pooled['multi-killer victims']:11.0f}"
                f"{pooled['share of victims 2+']:10.3f}"
                f"{control['share of victims 2+']:7.3f}"
                f"{1.0 / max(victims, 1.0):13.4f}{pooled['killers/kill (raw)']:7.3f}"
                f"{verdict:>10}"
            )
        print(f"    ^ {label}")


def context(levels: dict[str, dict], frozen: dict) -> None:
    """Print what else moved, so a rise cannot be read without its ecosystem.

    Milestone 4 read its highest ``killers/kill`` on the arm where every Predator was
    dead, and both pack columns move up in a collapsing team. So the kill rate, both
    speeds, the separation and the survivor count are printed beside the discriminator
    rather than in an appendix.
    """
    print()
    print("=== what else moved, because both pack columns rise in a dying team ===")
    header = "".join(f"{key:>20}" for key in CONTEXT)
    print(f"{'arm':>12}{header}{'pred survivors':>16}{'encircled prey':>16}")
    for _, live, reference in COMPARISONS:
        for tag, level in (
            (reference, frozen["arms"][reference]),
            (live, levels.get(live)),
        ):
            if level is None:
                continue
            pooled = level["behaviour pooled"]
            cells = "".join(f"{pooled[key]:20.3f}" for key in CONTEXT)
            survivors = float(
                np.mean([reading["pred survivors"] for reading in level["trained"]])
            )
            print(
                f"{tag:>12}{cells}{survivors:16.3f}"
                f"{pooled['encircled prey frac']:16.3f}"
            )


def directions(levels: dict[str, dict], frozen: dict) -> None:
    """Print the paired-seed direction verdict for each one-variable comparison.

    Paired by seed: seed *i* of an intent arm and seed *i* of its Milestone 5 partner
    share a training seed, so the sign of the difference is a within-seed reading. Three
    seeds cannot carry a significance test and two conclusions have been retracted here
    for over-claiming, so what is printed is direction agreement and the measured
    spread.
    """
    print()
    print("=== direction, paired by seed, one variable per comparison, no p-values ===")
    print(
        "  Each pair moves ONE thing: whether a Predator can read a teammate's motion."
    )
    for key in (
        ("encircle spread deg", "share of pairs >90 deg") + JOINT[:2] + CONTEXT[:1]
    ):
        print(f"  {key}")
        for label, live, reference in COMPARISONS:
            if live not in levels:
                continue
            verdict = direction(
                [reading[key] for reading in frozen["arms"][reference]["behaviour"]],
                [reading[key] for reading in levels[live]["behaviour"]],
            )
            print(f"    {label:>12} {reference:>8} -> {live:<12}{verdict}")


def sensors(levels: dict[str, dict]) -> None:
    """Print the saturation audit for the two new channels."""
    print()
    print("=== the new channels, and whether either saturates ===")
    for tag, level in levels.items():
        if "sensors" not in level:
            continue
        readings = "  ".join(
            f"{key} {value:.4f}" for key, value in level["sensors"].items()
        )
        print(f"  {tag:>12}  {readings}")
    print(
        "  Both channels are divided by the exact supremum of the relative speed the "
        "pair can reach -- the sum of the two agents' own sprint ceilings -- so the "
        "clip is unreachable by construction and the count above is the measurement of "
        "that, not an assertion of it."
    )
    print()
    print(
        "  did the Predator network USE the channel? mean |d action| when eight-float"
    )
    print("  groups are blanked in the observation and the same network re-reads it:")
    print(
        f"{'arm':>12}{'motion':>12}{'distance':>12}{'health':>12}"
        f"{'motion/distance':>18}"
    )
    for tag, level in levels.items():
        if "sensors" not in level:
            continue
        reading = level["sensors"]
        motion = reading["d|action| without motion"]
        distance = reading["d|action| without distance"]
        print(
            f"{tag:>12}{motion:12.4f}{distance:12.4f}"
            f"{reading['d|action| without health']:12.4f}"
            f"{motion / max(distance, 1e-9):18.3f}"
        )
    print(
        "  This is the question Milestone 3b's proximity reward was never asked and "
        "Milestone 5's hiding trait was: did the mechanism fire at all. A channel the "
        "network's action does not depend on has not been tested by an arm that "
        "trained with it, whatever the coordination columns say."
    )


def per_arm(level: dict, tag: str) -> None:
    """Print one intent arm's ecosystem per seed, against its own random control."""
    print()
    print(f"=== {tag}: ceilings {level['values'][0]:.1f}/{level['values'][1]:.1f} ===")
    for key in (
        "prey eaten/ep",
        "pred starved/ep",
        "prey starved/ep",
        "pred survivors",
        "prey survivors",
        "pred return",
        "prey return",
        "episode length",
    ):
        values = [reading[key] for reading in level["trained"]]
        control = [reading[key] for reading in level["control"]]
        readings = "  ".join(f"{value:8.3f}" for value in values)
        print(
            f"  {key:18s}{readings}   mean {float(np.mean(values)):8.3f}  range "
            f"{float(np.ptp(values)):6.3f}   random {float(np.mean(control)):8.3f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the report."""
    parser = argparse.ArgumentParser(description="Report Milestone 6's intent arms.")
    parser.add_argument(
        "--premise",
        action="store_true",
        help="Print the two premise readings and stop. Runs at any observation width.",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Measure every Milestone 5 arm and write scripts/m6_frozen_m5.py. Must be "
        "run BEFORE the observation widens, or their checkpoints cannot be loaded and "
        "the comparison is lost for good.",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Intent arms to report, e.g. --tags intent. Omit for both.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the premises, then every arm against the frozen Milestone 5 column."""
    arguments = build_arg_parser().parse_args(argv)
    print_premise(premise())
    if arguments.premise:
        return 0
    if arguments.freeze:
        write_frozen(frozen_payload())
        return 0

    from scripts.m6_frozen_m5 import FROZEN  # noqa: PLC0415

    check_frozen(FROZEN)
    print()
    print(
        f"Milestone 5's column is frozen at observation width "
        f"{FROZEN['observation width']} "
        f"({FROZEN['fields per neighbour']} fields per neighbour); this build is "
        f"{obs.OBS_DIM} ({obs.NEIGHBOR_FIELDS}). Those checkpoints are refused by name "
        "and their figures cannot be re-measured, which is why they were taken first."
    )
    wanted = arguments.tags or [INTENT.tag(values) for values in INTENT.levels]
    levels: dict[str, dict] = {}
    for values in INTENT.levels:
        tag = INTENT.tag(values)
        if tag not in wanted:
            continue
        level = read_level(INTENT, values, True)
        level["tag"] = tag
        level["values"] = values
        level["sensors"] = sensory_pass(level)
        # The control's own spread, for BOTH halves of the encirclement measure. The
        # discriminator asks whether the arm rises above its control by more than the
        # control's spread, and that question has two answers here because the
        # measure has two statistics -- the mean pair spread and the share of pairs
        # past 90 degrees. Reporting the spread test on one of them and not the other
        # would be choosing the reading after seeing it.
        for key, numerator, column in (
            (
                "control draws by encirclement",
                "encircle_spread_sum",
                "encircle spread deg",
            ),
            ("control draws by wide share", "encircle_wide", "share of pairs >90 deg"),
        ):
            draws, pooled = control_by_draw(level, numerator, "encircle_pairs")
            measured = pooled[numerator] / pooled["encircle_pairs"]
            assert abs(measured - level["behaviour control"][column]) < 1e-9, (
                "the per-draw control does not partition the pooled control on "
                f"{column!r}: {measured} against {level['behaviour control'][column]}"
            )
            level[key] = draws
        levels[tag] = level
        per_arm(level, tag)
    control_cross_check(levels, FROZEN)
    encirclement(levels, FROZEN)
    joint_kills(levels, FROZEN)
    context(levels, FROZEN)
    sensors(levels)
    directions(levels, FROZEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
