"""Milestone 7: does packing appear once a pack kill feeds the whole pack?

Eight mechanisms have failed to produce packing -- a proximity reward, damage
sharing, visible wounds, a priced swing, more time, a chase asymmetry, concealment and
a teammate's visible motion -- and Milestone 6 closed the last loophole in the
diagnosis, so what is left is arithmetic rather than information. This report measures
that arithmetic first, in the arena, and then measures whether inverting it changed any
behaviour.

**Three arms, one variable per comparison.**

* ``runs/m6_intent`` -- the reference, and it is a LIVE arm rather than a frozen table.
  M6.1 widened the observation to 136 floats, which is why the 120-wide reference arm
  ``runs/m3d_cost_c000`` cannot be loaded at all: it is asserted by
  :func:`~scripts.m3d_cost_sweep.check_reference_arm` and never read. The M6 default-
  arena arm is the same 136-wide arena and the same 80 iterations x 3 seeds, and it
  records **no carcass block** -- so ``resolve_carcass_config`` replays it under the
  damage-weighted split, which is the arena it trained in. That is the one-variable
  comparison and it is re-measurable today, unlike Milestone 6's frozen Milestone 5
  column.
* ``runs/m7_carcass`` -- undivided capture credit, ``carcass_share`` 1.0.
* ``runs/m7_carcass_lean`` -- undivided capture credit, ``carcass_share`` 0.0, i.e. the
  old energy arithmetic **exactly**. It separates the reward half of the change from the
  energy half, and it is the arm whose uniform-random control must reproduce the
  reference arm's bit for bit: a random policy cannot read a reward rule, and at
  ``carcass_share`` 0.0 nothing in the dynamics moved either.

**Two premises are measured rather than quoted**, because this project has been handed
false ones twice. :func:`premise` drives scripted strikes in an empty arena to measure
(1) that two Predators on one Prey really do kill about twice as fast as one alone, and
(2) what each rule pays them for it per unit of time. The design argument asserts that
the split rule makes packing exactly neutral and that undivided credit makes it worth
2x. Those
are arithmetic claims about this arena and they are checkable.

**The degenerate win is watched for explicitly.** Undivided credit multiplies the reward
available, so a rise in the joint share alongside a collapsed kill rate is not the
result. Kill rates are quoted per 200 decision steps, victim counts sit beside every
share, and the share of Predator return that is capture credit is reported per arm.

Run: ``python -m scripts.m7_carcass_report``, or ``--premise`` for the arithmetic alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.m3d_cost_report import CONTROL_DRAWS
from scripts.m3d_cost_sweep import PARAMETERS, SEEDS, check_reference_arm
from scripts.m4_time_report import control_by_draw
from scripts.m5_hare_report import MIN_VICTIMS
from scripts.reward_decomposition import Decomposition
from scripts.reward_decomposition import run_episode as decompose_episode
from scripts.tuning_report import direction, read_level
from scripts.viewer_behaviour_probe import (
    ENCIRCLE_RADIUS,
    EVAL_SEEDS,
    WIDE_SPREAD_DEG,
    build_env,
    uniform_encirclement_reference,
)
from src.envs import observation as obs
from src.envs.core_env import (
    DECISION_HZ,
    STRIKE_COOLDOWN_STEPS,
    ApexMatrixEnv,
    CarcassConfig,
)
from src.envs.rewards import CAPTURE_REWARD
from src.visualization.run_loader import (
    _config_section,
    load_team_policies,
    resolve_carcass_config,
    resolve_env_config,
    resolve_metabolism_config,
)

INTENT = PARAMETERS["intent"]
CARCASS = PARAMETERS["carcass"]
# The reference level and the two treatment levels, fixed here rather than chosen after
# reading anything. Each pair below moves exactly one thing.
REFERENCE = ("intent", INTENT, INTENT.levels[INTENT.default_index])
ARMS = (
    ("carcass", CARCASS, (True, 1.0)),
    ("carcass_lean", CARCASS, (True, 0.0)),
)
COMPARISONS = (
    ("the reward rule, energy held exactly", "carcass_lean"),
    ("the reward rule and a whole carcass", "carcass"),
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
STRIKE = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
REST = np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)


def _arena(hunters: int, carcass: CarcassConfig) -> ApexMatrixEnv:
    """Return an empty arena with ``hunters`` Predators parked in strike geometry.

    Nothing here is a policy. The Prey is held still and every Predator faces it from
    inside its own strike arc, so what the duels below measure is the arena's own
    accounting rather than any behaviour.
    """
    environment = ApexMatrixEnv(
        num_predators=hunters,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=256,
        arena_size=200.0,
        carcass=carcass,
    )
    environment.reset(seed=0)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (100.0, 100.0)
    prey.velocity[:] = 0.0
    for index, (offset, facing) in enumerate(
        ((-3.0, 0.0), (3.0, float(np.pi)), (0.0, float(np.pi / 2.0)))[:hunters]
    ):
        predator = world.agents[f"predator_{index}"]
        predator.velocity[:] = 0.0
        predator.position[:] = (100.0 + offset, 100.0 if offset else 97.0)
        predator.orientation = facing
        predator.energy = 10.0
    world.steps_since_struck[:] = 0
    return environment


def strike_period(steps: int = 64) -> dict[str, float]:
    """Measure how often one Predator's strike actually lands, in decision steps.

    The Prey is topped back up to full health on every step so that it cannot die and
    the sequence of landings is not cut short. What comes back is the gap between
    consecutive landings, which is the quantity every rate below is divided by --
    ``STRIKE_COOLDOWN_STEPS`` is 10 and the landings measure as 1, 11, 21, so the gap is
    10 and the elapsed time to a two-strike kill is 11. Both numbers are real and they
    are one apart, which has already been mis-stated twice in this repository.
    """
    environment = _arena(1, CarcassConfig())
    world = environment.world
    landed: list[int] = []
    for _ in range(steps):
        world.health[world.team_rows(obs.PREY)] = obs.MAX_HEALTH
        world.energy[:] = obs.MAX_ENERGY
        _, _, _, _, infos = environment.step({"predator_0": STRIKE, "prey_0": REST})
        if infos["predator_0"]["damage_dealt"] > 0.0:
            landed.append(int(world.step))
    environment.close()
    gaps = np.diff(np.array(landed, dtype=np.float64))
    return {
        "landings": float(len(landed)),
        "first landing": float(landed[0]),
        "gap between landings": float(gaps.min()),
        "gaps agree": float(gaps.min() == gaps.max()),
        "cooldown constant": float(STRIKE_COOLDOWN_STEPS),
    }


def duel(carcass: CarcassConfig, hunters: int) -> dict[str, float]:
    """Kill one Prey with ``hunters`` Predators, and report what it took and paid."""
    environment = _arena(hunters, carcass)
    world = environment.world
    prey = world.agents["prey_0"]
    paid = np.zeros(hunters)
    energy = np.zeros(hunters)
    mine = 0
    steps = 0
    while prey.alive and steps < 64:
        actions = {f"predator_{index}": STRIKE for index in range(hunters)}
        actions["prey_0"] = REST
        before = np.array(
            [world.agents[f"predator_{i}"].energy for i in range(hunters)]
        )
        _, _, _, _, infos = environment.step(actions)
        steps += 1
        for index in range(hunters):
            info = infos[f"predator_{index}"]
            paid[index] += CAPTURE_REWARD * float(info["capture_credit"])
            energy[index] += max(
                float(world.agents[f"predator_{index}"].energy) - before[index], 0.0
            )
        mine += int(infos["predator_0"]["damage_dealt"] > 0.0)
    environment.close()
    return {
        "hunters": float(hunters),
        "steps to the kill": float(steps),
        "my strikes per kill": float(mine),
        "my reward per kill": float(paid[0]),
        "team reward per kill": float(paid.sum()),
        "my carcass energy per kill": float(energy[0]),
        "team carcass energy per kill": float(energy.sum()),
    }


def premise(period: float) -> dict[str, dict[str, float]]:
    """Measure the arithmetic the argument rests on, in the arena and not on paper.

    Four duels -- one hunter and two, under each accounting rule -- and one sustained
    rate derived from three measured quantities per duel: the strikes **this** Predator
    had to land for the kill, the reward it was paid for it, and the gap between its
    landings from :func:`strike_period`. A Predator that must land two strikes waits one
    gap between them; a pair each land one. So the sustained reward rate per Predator is
    ``my reward per kill / (my strikes per kill * gap)``, and every input to it is a
    measurement.

    **The rate is the quantity that matters and the latency is not.** A pair empties a
    Prey in one step against the eleven a lone hunter needs, which looks like an 11x
    advantage and is not one: both Predators are then on cooldown, so what a pack buys
    is one Predator-strike per kill instead of two. That is the 2x the argument runs
    from, and dividing the capture two ways cancels it exactly -- which is the claim
    this function exists to check rather than repeat.
    """
    split = CarcassConfig()
    whole = CarcassConfig(undivided_capture_credit=True, carcass_share=1.0)
    duels = {
        "split, alone": duel(split, 1),
        "split, pair": duel(split, 2),
        "undivided, alone": duel(whole, 1),
        "undivided, pair": duel(whole, 2),
    }
    for reading in duels.values():
        reading["steps per kill, sustained"] = reading["my strikes per kill"] * period
        reading["my reward per 100 steps"] = (
            100.0 * reading["my reward per kill"] / reading["steps per kill, sustained"]
        )
    return duels


def print_premise(period: dict[str, float], duels: dict[str, dict[str, float]]) -> None:
    """Print the duels and the two ratios the whole argument rests on."""
    print("=== the arithmetic, measured in the arena and not quoted ===")
    print(
        f"  strike landings: {period['landings']:.0f} of them, first at step "
        f"{period['first landing']:.0f} at {DECISION_HZ:.0f} Hz, every gap "
        f"{period['gap between landings']:.0f} decision steps (all gaps equal: "
        f"{bool(period['gaps agree'])}) against STRIKE_COOLDOWN_STEPS = "
        f"{period['cooldown constant']:.0f}. Rates below divide by the measured gap."
    )
    columns = (
        "steps to the kill",
        "my strikes per kill",
        "my reward per kill",
        "steps per kill, sustained",
        "my reward per 100 steps",
        "my carcass energy per kill",
    )
    print(f"{'duel':>18}" + "".join(f"{key:>28}" for key in columns))
    for label, reading in duels.items():
        print(f"{label:>18}" + "".join(f"{reading[key]:28.3f}" for key in columns))
    for rule in ("split", "undivided"):
        alone = duels[f"{rule}, alone"]
        pair = duels[f"{rule}, pair"]
        latency = alone["steps to the kill"] / max(pair["steps to the kill"], 1.0)
        rate = pair["my reward per 100 steps"] / max(
            alone["my reward per 100 steps"], 1e-9
        )
        energy = pair["my carcass energy per kill"] / max(
            alone["my carcass energy per kill"], 1e-9
        )
        print(
            f"  {rule:>9}: the pair empties the Prey {latency:.1f}x sooner, and each "
            f"hunter earns {rate:.2f}x the reward per unit of time that hunting alone "
            f"earns it, on {energy:.2f}x the food."
        )
    print(
        "  1.00 is the order's diagnosis -- a 2x speedup divided two ways is exactly "
        "neutral, so no gradient toward packing has ever existed. 2.00 is the "
        "treatment. Both are properties of the accounting rather than of any policy, "
        "and the latency column is the misleading one: after a joint kill both hunters "
        "are on cooldown."
    )


def read_arm(tag: str, parameter, values) -> dict:
    """Measure one arm: ecosystem from its own summaries, behaviour from the probe.

    Also records the control's own spread over :data:`CONTROL_DRAWS` draws for both
    halves of the encirclement measure, because "above its control by more than the
    control's spread" is a question one control number cannot settle, and asking it of
    the mean pair spread but not of the share past 90 degrees would be choosing the
    reading after seeing it.
    """
    level = read_level(parameter, values, True)
    level["tag"] = tag
    level["values"] = list(values)
    level["carcass"] = resolve_carcass_config(level["runs"][0])
    for key, numerator, column in (
        ("control draws by encirclement", "encircle_spread_sum", "encircle spread deg"),
        ("control draws by wide share", "encircle_wide", "share of pairs >90 deg"),
    ):
        draws, pooled = control_by_draw(level, numerator, "encircle_pairs")
        measured = pooled[numerator] / pooled["encircle_pairs"]
        assert abs(measured - level["behaviour control"][column]) < 1e-9, (
            "the per-draw control does not partition the pooled control on "
            f"{column!r}: {measured} against {level['behaviour control'][column]}"
        )
        level[key] = draws
    return level


def provenance(levels: dict[str, dict]) -> None:
    """Print where every column comes from, and assert the comparison is one variable.

    Three things are checked rather than described. The reference arm
    ``runs/m3d_cost_c000`` is still ``configs/default.yaml`` and still records no
    carcass block, so citing it is honest even though its 120-wide weights cannot be
    loaded. The
    arm this report actually compares against, ``runs/m6_intent``, records no carcass
    block either -- which is what makes it replay under the damage-weighted split rather
    than under whichever rule this build ships. And each treatment arm records the level
    it is filed as, which ``read_level`` has already asserted field by field.
    """
    check_reference_arm()
    print("=== where each column comes from ===")
    print(
        f"  observation width {obs.OBS_DIM} ({obs.NEIGHBOR_FIELDS} fields per "
        f"neighbour), {len(list(EVAL_SEEDS))} held-out layouts x {len(list(SEEDS))} "
        f"seeds, {CONTROL_DRAWS} uniform-random draws per arm on the same layouts."
    )
    print(
        "  runs/m3d_cost_c000 is asserted as the committed default and NEVER loaded: "
        "M6.1 widened the observation to 136 floats and its weights are 120 wide. The "
        "reference column below is runs/m6_intent, which is the same arena at the same "
        "width, and unlike Milestone 6's reference it is measured live today."
    )
    for tag, level in levels.items():
        recorded = _config_section(Path(level["runs"][0]), "carcass")
        print(
            f"  {tag:>13}  {level['runs'][0]:<26} carcass block "
            f"{'absent' if recorded is None else recorded}  -> {level['carcass']}"
        )
    reference = levels[REFERENCE[0]]["carcass"]
    assert reference == CarcassConfig(), (
        "the reference arm does not replay under the damage-weighted split, so the "
        f"comparison is not one variable: {reference}"
    )
    for tag, _, values in ARMS:
        if tag not in levels:
            continue
        arm = levels[tag]["carcass"]
        assert arm.undivided_capture_credit is bool(values[0])
        assert arm.carcass_share == values[1]


M6_PUBLISHED = (
    ("killers/kill (cyc)", 1.0649, 5e-4),
    ("encircle spread deg", 70.78, 5e-3),
    ("kills/200 steps", 2.140, 5e-4),
)
M6_PUBLISHED_CONTROL = (
    ("killers/kill (cyc)", 1.033, 5e-4),
    ("encircle spread deg", 71.89, 5e-3),
)


def reference_reproduces(level: dict) -> None:
    """Assert the reference arm still reads what Milestone 6 published for it.

    **The check that the treatment did not move the control.** Milestone 7 edited the
    arena's damage accounting, and ``runs/m6_intent`` is the arm every column here is
    compared against -- so if this build replays it differently from the build that
    trained it, the comparison is between two arenas rather than two rules and nothing
    below means anything. The figures are the published Milestone 6 ones, quoted to
    the precision they were published at.

    This is the check Milestone 6 could not run: its reference column was frozen in a
    generated module because the 120-wide checkpoints had stopped loading, so there was
    nothing to re-measure. Keeping the carcass rule out of the default made this one
    possible, which is most of why it was kept out.
    """
    for key, expected, tolerance in M6_PUBLISHED:
        measured = level["behaviour pooled"][key]
        assert abs(measured - expected) <= tolerance, (
            f"the reference arm no longer reads what Milestone 6 published for "
            f"{key!r}: {measured} against {expected}. Milestone 7 changed the arena "
            "the reference is measured in, so every comparison below is two-variable"
        )
    for key, expected, tolerance in M6_PUBLISHED_CONTROL:
        measured = level["behaviour control"][key]
        assert abs(measured - expected) <= tolerance, (
            f"the reference arm's uniform-random control no longer reads what "
            f"Milestone 6 published for {key!r}: {measured} against {expected}"
        )
    print(
        "  runs/m6_intent reproduces every figure Milestone 6 published for it: "
        + ", ".join(
            f"{key} {level['behaviour pooled'][key]:.4f}" for key, _, _ in M6_PUBLISHED
        )
        + ". The carcass rule stayed out of the shipped default precisely so that this "
        "was checkable rather than frozen."
    )


def payout(levels: dict[str, dict]) -> None:
    """Print what the rule actually paid, which is the "did it fire" reading.

    **A reward rule cannot be ablated the way Milestone 6 ablated an observation
    channel**, and pretending otherwise would be the dishonest version of this section:
    the reward never enters the forward pass, so blanking it moves no action and the
    same network behaves identically under both rules by construction. What can be
    measured is whether the training signal differed, and by how much. Two halves.

    **The marginal incentive** is in the premise table above: joining a teammate on one
    Prey pays 2.00x hunting alone under undivided credit and 1.00x under the split. That
    is the gradient the arm was given.

    **The realized payout** is here, and it is a counterfactual on identical
    trajectories. The split rule pays exactly one capture per dead Prey however many
    Predators worked on it, so total capture credit under the split is the victim count
    and under undivided credit it is the **paid** contributor-victim pair count.

    That pair count is ``killers/kill (paid)`` and **not** ``killers/kill (raw)``, which
    is what this section used to divide by. Raw counts every row holding standing damage
    against the victim; ``_apply_damage`` zeroes the rows of contributors that starved
    before it died and renormalizes the share over the survivors, so a Predator can be
    in the raw count and in nobody's income. On the reference arm that is 90 raw pairs
    against 89 living, i.e. a counterfactual uplift of 1.1558x where "exactly
    ``killers/kill (raw)``" printed 1.1688x. The treatment arms happen to be exact, so
    the word did no damage to a published figure -- it was still wrong, and the arm it
    was wrong on is the reference every column here is compared against.

    Both quantities are printed and one of them is a **counterfactual**: an arm banks
    the column matching the rule it trained under, and the other column is what the
    other rule would have paid for the same kills. ``credit paid`` is neither a
    reconstruction nor a claim -- it is ``capture_credit`` summed out of the arena over
    the same rollouts -- and it is asserted against whichever of the two columns the
    arm's own rule selects, which is the check that the rule fired at all.

    Read the marginal and the realized figures together. A marginal 2x that is realized
    as 1.05x means the rule was live and the behaviour it pays for was rare -- which is
    a finding about the policy, not about the mechanism.
    """
    print()
    print("=== did the rule fire, and how much did it pay ===")
    print(
        f"{'arm':>13}{'credit paid':>13}{'undivided pays':>16}"
        f"{'split pays':>12}{'uplift':>9}{'per seed':>26}{'victims':>9}"
        f"{'raw pairs':>11}{'shared (cyc)':>14}"
    )
    for tag, level in levels.items():
        pooled = level["behaviour pooled"]
        victims = pooled["victims"]
        undivided = pooled["paid pairs"]
        uplift = pooled["killers/kill (paid)"]
        actual = pooled["credit paid"]
        expected = undivided if level["carcass"].undivided_capture_credit else victims
        # Relative, because ``damage_dealt`` is float32: a split-rule share sums to 1.0
        # to about 5e-9 per victim, and a rule mismatch is a whole capture out.
        assert abs(actual - expected) <= 1e-6 * max(expected, 1.0), (
            f"{tag} paid {actual} capture credits over the rollout where its own "
            f"carcass rule {level['carcass']} pays {expected}. Either the arm is being "
            "replayed under the other rule or the payout column below is a "
            "reconstruction of something the arena did not do"
        )
        per_seed = "  ".join(
            f"{reading['killers/kill (paid)']:.3f}" for reading in level["behaviour"]
        )
        print(
            f"{tag:>13}{actual:13.1f}{undivided:16.1f}{victims:12.1f}"
            f"{uplift:9.4f}{per_seed:>26}{victims:9.0f}"
            f"{pooled['killers/kill (raw)'] * victims:11.1f}"
            f"{pooled['multi-killer victims']:14.0f}"
        )
    print(
        "  shared (cyc) is victims with two contributors inside one strike cycle, "
        "which is the discriminator's count; credit_floor below counts shared kills by "
        "who was PAID, which is a larger number. Every column is in units of "
        "CAPTURE_REWARD over the pooled 12 layouts x 3 "
        "seeds. credit paid is read out of the arena; of the two columns beside it the "
        "arm banked the one its own rule names and the other is the COUNTERFACTUAL -- "
        "so intent's undivided column and both treatment arms' split column are what "
        "the other rule would have paid on the same kills."
    )
    print(
        "  raw pairs is the same count over every row holding standing damage, dead "
        "ones included, and it is the number this table used to divide by: it is an "
        "upper bound on what any rule can pay, because _apply_damage pays nobody who "
        "starved before the victim died."
    )


def credit_floor(levels: dict[str, dict]) -> None:
    """Print who the whole capture was paid to, and how much work they had done.

    **The rule has a discontinuity at zero and it is left there on purpose.**
    ``core_env`` line ``contributed = damage_share > 0.0`` sets no floor, so any nonzero
    standing damage buys the same whole ``CAPTURE_REWARD`` as doing half the work. That
    is deliberate -- a floor is a second free parameter and nothing here would have
    justified a value for it -- but it is only honest while somebody reports
    the distribution the rule is paying over, which nothing did.

    So: shared kills by the **paid** count, how many of them paid a Predator whose last
    hit landed outside one ``STRIKE_COOLDOWN_STEPS`` cycle of the kill, and what the
    secondary payees actually held. A stale payee is the case the floor would have
    caught: a bite taken long before, healed off or not, collecting a full capture for a
    kill it was not present at.

    **What the distribution says is that the missing floor is latent rather than live,
    and staleness is the part that fired.** No minor payee on any arm held under a
    quarter of the damage: ``strike_damage`` is 65 of a 100 health bar, so a Prey dies
    to two landed strikes and the second is capped at the 35 it had left. A shared kill
    here splits about 65/35 and cannot split 95/5, which is the case a floor would have
    been for -- at the tuning map's lower damage levels, where a kill takes three or
    four strikes, it would be reachable. What the rule *did* pay for is taking turns: on
    ``carcass_lean`` 14 of 18 shared kills paid a whole capture to a contributor whose
    last hit was outside the finishing cycle, and in 10 of those 14 that payee was the
    **larger** contributor -- it wounded the Prey and somebody else finished it a cycle
    or more later. That is the accounting channel undivided credit opens and prices at
    the same rate as converging, which is why ``killers/kill (cyc)`` rather than this
    count is the discriminator's column.

    The energy line is the other half, and it is the size of the intervention rather
    than of the incentive. ``carcass_share`` only ever touches a kill with two or more
    living contributors, so the extra food it put into an arm is
    ``capture_energy * carcass_share * (paid pairs - victims)`` -- an upper bound,
    because ``_apply_damage`` clamps at ``MAX_ENERGY``. On an arm with a handful of
    shared kills that is a couple of energy per Predator-episode, which is the figure
    any claim that this arm's Predators were better fed has to be made against.
    """
    print()
    print("=== who the whole capture was paid to, and the floor there is not ===")
    print(
        f"{'arm':>13}{'shared (paid)':>15}{'a stale payee':>15}{'minor payees':>14}"
        f"{'mean share':>12}{'<0.25':>7}{'<0.10':>7}{'stale':>7}{'paid pairs':>12}"
        f"{'victims':>9}"
    )
    for tag, level in levels.items():
        pooled = level["behaviour pooled"]
        print(
            f"{tag:>13}{pooled['shared kills (paid)']:15.0f}"
            f"{pooled['shared kills, a stale payee']:15.0f}"
            f"{pooled['minor payees']:14.0f}{pooled['minor payee share']:12.4f}"
            f"{pooled['minor payees <0.25']:7.0f}{pooled['minor payees <0.10']:7.0f}"
            f"{pooled['minor payees stale']:7.0f}"
            f"{pooled['paid pairs']:12.0f}{pooled['victims']:9.0f}"
        )
    print(
        "  a minor payee is a paid contributor other than the largest one on its kill, "
        "and mean share is the damage share it held -- every one of them was paid a "
        "whole CAPTURE_REWARD for it. stale means its last hit landed more than "
        f"{STRIKE_COOLDOWN_STEPS} decision steps before the kill."
    )
    episodes = len(list(EVAL_SEEDS)) * len(SEEDS)
    for tag, level in levels.items():
        carcass = level["carcass"]
        if not carcass.carcass_share:
            continue
        pooled = level["behaviour pooled"]
        config = resolve_env_config(level["runs"][0])
        capture_energy = resolve_metabolism_config(level["runs"][0]).capture_energy
        extra = (
            capture_energy
            * carcass.carcass_share
            * (pooled["paid pairs"] - pooled["victims"])
        )
        print(
            f"  {tag:>13}: the whole-carcass rule fed the arm at most {extra:.1f} "
            f"energy beyond the split over {episodes} episodes -- "
            f"{extra / (config.num_predators * episodes):.2f} per Predator-episode "
            f"against a {capture_energy:.0f}-energy carcass and "
            f"{pooled['kills/200 steps']:.3f} kills per 200 steps. That is the size of "
            "the energy intervention, and a kill-rate change of this arm's size moves "
            "an order of magnitude more food than it does."
        )


def joint_kills(levels: dict[str, dict]) -> None:
    """Print the joint-kill share per arm, with its victim count and its chance floor.

    Half of the discriminator, and the column eight mechanisms have failed on, so a rise
    here is directly comparable with eight failures. It is a share of **damage** events
    and therefore cannot see herding at all, which is what the encirclement table exists
    for.

    ``DEGENERATE`` below :data:`MIN_VICTIMS` pooled victims is Milestone 5's gate rather
    than a third verdict to argue around: the share is then a ratio of small integers
    and one more co-attacked kill moves it by 1/victims.
    """
    print()
    print("=== the joint-kill share, the column eight mechanisms have failed on ===")
    print(
        f"{'arm':>13}{'killers/kill cyc':>18}{'per seed':>26}{'ctrl':>7}{'gap':>8}"
        f"{'victims':>9}{'2+ killers':>11}{'share 2+':>10}{'ctrl':>7}"
        f"{'1 kill moves':>13}{'verdict':>12}"
    )
    for tag, level in levels.items():
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        victims = pooled["victims"]
        per_seed = "  ".join(
            f"{reading['killers/kill (cyc)']:.3f}" for reading in level["behaviour"]
        )
        print(
            f"{tag:>13}{pooled['killers/kill (cyc)']:18.4f}{per_seed:>26}"
            f"{control['killers/kill (cyc)']:7.3f}"
            f"{pooled['killers/kill (cyc)'] - control['killers/kill (cyc)']:+8.4f}"
            f"{victims:9.0f}{pooled['multi-killer victims']:11.0f}"
            f"{pooled['share of victims 2+']:10.3f}"
            f"{control['share of victims 2+']:7.3f}"
            f"{1.0 / max(victims, 1.0):13.4f}"
            f"{'DEGENERATE' if victims < MIN_VICTIMS else '':>12}"
        )


def encirclement(levels: dict[str, dict], geometric: dict[str, float]) -> None:
    """Print encirclement per arm against its own control, the spread, and the geometry.

    The other half of the discriminator, and the half that needs no hit to fire: two
    Predators penning a Prey between them and never landing a blow are invisible to
    every damage column this project owns. Three references, none of them optional --
    the arm's own uniform-random control on the same layouts, that control's spread over
    :data:`CONTROL_DRAWS` draws, and the arena's own isotropic geometry.
    """
    print()
    print(f"=== encirclement inside {ENCIRCLE_RADIUS:.0f} m, no hit required ===")
    print(
        f"  geometric null for this arena: spread "
        f"{geometric['encircle spread deg']:.2f} deg, share >"
        f"{WIDE_SPREAD_DEG:.0f} deg {geometric['share of pairs >90 deg']:.4f} over "
        f"{geometric['pairs']:.0f} uniform pair-observations. Isotropic would be "
        "exactly 90.00 and 0.5000; the walls account for the difference."
    )
    print(
        f"{'arm':>13}{'spread deg':>12}{'per seed':>26}{'ctrl':>8}{'ctrl spread':>12}"
        f"{'gap':>8}{'beats spread':>14}{'>90 share':>11}{'ctrl':>7}"
        f"{'ctrl spread':>12}{'gap':>9}{'beats spread':>14}{'pairs':>9}"
    )
    for tag, level in levels.items():
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        draws = level["control draws by encirclement"]
        spread = float(np.ptp(draws))
        gap = pooled["encircle spread deg"] - control["encircle spread deg"]
        wide_draws = level["control draws by wide share"]
        wide_spread = float(np.ptp(wide_draws))
        wide_gap = pooled["share of pairs >90 deg"] - control["share of pairs >90 deg"]
        per_seed = "  ".join(
            f"{reading['encircle spread deg']:7.2f}" for reading in level["behaviour"]
        )
        print(
            f"{tag:>13}{pooled['encircle spread deg']:12.2f}{per_seed:>26}"
            f"{control['encircle spread deg']:8.2f}{spread:12.2f}{gap:+8.2f}"
            f"{str(gap > spread):>14}{pooled['share of pairs >90 deg']:11.4f}"
            f"{control['share of pairs >90 deg']:7.3f}{wide_spread:12.4f}"
            f"{wide_gap:+9.4f}{str(wide_gap > wide_spread):>14}"
            f"{pooled['encircle pairs']:9.0f}"
        )


def degenerate_watch(levels: dict[str, dict], shares: dict[str, list[float]]) -> None:
    """Print the four readings that separate a result from a degenerate win.

    Undivided credit multiplies the reward available, so this table is not an appendix.
    Every column here is one of the ways it could go: whether hunting became rare
    because one kill now feeds several Predators, whether a rise in the joint share is
    a ratio over
    five victims, whether Predator return inflated with no behaviour behind it, and
    whether Prey mortality moved at all -- because Predators that coordinate and kill no
    more have not moved the ecosystem.
    """
    print()
    print("=== the degenerate win, watched for explicitly ===")
    print(
        f"{'arm':>13}{'kills/200 steps':>17}{'per seed':>22}{'ctrl':>7}{'victims':>9}"
        f"{'prey eaten/ep':>15}{'prey starved/ep':>17}{'pred starved/ep':>17}"
        f"{'pred survivors':>16}"
    )
    for tag, level in levels.items():
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        per_seed = "  ".join(
            f"{reading['kills/200 steps']:.3f}" for reading in level["behaviour"]
        )
        trained = level["trained"]
        print(
            f"{tag:>13}{pooled['kills/200 steps']:17.3f}{per_seed:>22}"
            f"{control['kills/200 steps']:7.3f}{pooled['victims']:9.0f}"
            + "".join(
                f"{float(np.mean([reading[key] for reading in trained])):>{width}.3f}"
                for key, width in (
                    ("prey eaten/ep", 15),
                    ("prey starved/ep", 17),
                    ("pred starved/ep", 17),
                    ("pred survivors", 16),
                )
            )
        )
    print()
    print(
        f"{'arm':>13}{'pred return':>13}{'per seed':>24}{'random':>9}"
        f"{'capture pts':>13}{'per seed':>22}{'% of gross':>12}{'prey return':>13}"
        f"{'mortality/ep':>14}"
    )
    for tag, level in levels.items():
        trained = level["trained"]
        returns = [reading["pred return"] for reading in trained]
        control = [reading["pred return"] for reading in level["control"]]
        reading = shares.get(tag, [])
        points = [entry["capture per predator-episode"] for entry in reading]
        gross = [entry["% of gross positive"] for entry in reading]
        print(
            f"{tag:>13}{float(np.mean(returns)):13.3f}"
            + f"{'  '.join(f'{value:.2f}' for value in returns):>24}"
            + f"{float(np.mean(control)):9.3f}"
            + f"{float(np.mean(points)) if points else float('nan'):13.3f}"
            + f"{'  '.join(f'{value:.2f}' for value in points):>22}"
            + f"{float(np.mean(gross)) if gross else float('nan'):12.1f}"
            + f"{float(np.mean([r['prey return'] for r in trained])):13.3f}"
            + f"{float(np.mean([r['mortality/ep'] for r in trained])):14.3f}"
        )
    print(
        "  capture pts is what the capture term paid one Predator in one episode. Read "
        "that absolute column: % of gross POSITIVE reward beside it is nearly "
        "degenerate, sitting in a two-point band on every arm, because with both "
        "proximity coefficients priced at 0.0 capture credit is almost the whole of "
        "gross positive Predator reward. It is the absolute column doing the work."
    )
    print(
        "  the share of NET return is a different quantity and is NOT reportable in "
        "this arena: 3.4 of 4 Predators starve, so net Predator return sits within a "
        "point of zero and takes either sign. Measured per seed, which is why:"
    )
    for tag, level in levels.items():
        cells = []
        for entry in shares.get(tag, []):
            net = entry["net per predator-episode"]
            capture = entry["capture per predator-episode"]
            cells.append(f"{100.0 * capture / net:+.1f}%" if net else "n/a")
        print(f"    {tag:>13} capture as % of NET return: {'  '.join(cells)}")
    print(
        "  those are one denominator crossing zero and nothing else. See "
        "capture_shares, which returns all three and says so."
    )


def control_cross_check(levels: dict[str, dict]) -> None:
    """Assert the lean arm's random control reproduces the reference's, bit for bit.

    **The one exact cross-check this milestone owns, and it cuts both ways.**
    ``carcass_lean`` differs from ``m6_intent`` in the reward rule alone: at
    ``carcass_share`` 0.0 the energy arithmetic is ``damage_share + 0.0 * (1 -
    damage_share)``, which is ``damage_share`` exactly in floating point. A
    uniform-random policy cannot read a reward rule and nothing else in the dynamics
    moved, so the two
    controls are the same twelve episodes computed twice and every column must agree to
    the last bit. If they do not, the arms are not the pair they are filed as.

    ``carcass`` is the other half, and it is asserted in the **opposite** direction. It
    feeds every contributor a whole carcass, so a random team that happens to share a
    kill banks more energy, survives longer and diverges -- its control *must* differ.
    That divergence is a measurement rather than a nuisance: it is the energy half of
    the treatment reaching the arena with no policy involved at all, which is the
    strongest form of "the mechanism fired" available for a rule the network cannot
    observe.

    **Both branches assert, because for one milestone this one only printed.** The
    shipped version of this function asserted for ``carcass_lean`` and merely printed
    for ``carcass``, and its own output then read "0 of 15 columns differ" inside a
    sentence saying they must -- which is what a probe replaying every arm under the
    split rule looks like from here. That is the one defect in this repository whose
    failure mode was a *fake success*: with
    :func:`~scripts.viewer_behaviour_probe.build_env` resolving ``carcass=None`` the
    whole report completes at exit 0 with both discriminator clauses firing, measured
    on two arms replayed in the arena the milestone existed to change. The equality is
    now a two-sided check: the lean arm's control must reproduce the reference's to the
    last bit and the whole-carcass arm's control must not.
    """
    print()
    print("=== the uniform-random control, against the reference arm's own ===")
    reference = levels[REFERENCE[0]]["behaviour control"]
    columns = ENCIRCLEMENT + JOINT + CONTEXT
    for tag, _, _ in ARMS:
        if tag not in levels:
            continue
        here = levels[tag]["behaviour control"]
        differing = [key for key in columns if here[key] != reference[key]]
        if tag == "carcass_lean":
            assert not differing, (
                "carcass_lean's random control does not reproduce m6_intent's on "
                f"{differing}, though the two arenas differ only in a reward rule a "
                "random policy cannot read: "
                + ", ".join(
                    f"{key} {here[key]!r} vs {reference[key]!r}" for key in differing
                )
            )
            print(
                f"  {tag:>13}: every one of {len(columns)} columns identical to the "
                f"last bit, e.g. encirclement {here['encircle spread deg']!r} over "
                f"{here['encircle pairs']:.0f} pairs. A reward rule cannot move a "
                "random policy, and at carcass_share 0.0 nothing else moved either."
            )
        else:
            assert differing, (
                f"{tag}'s uniform-random control reproduces m6_intent's on all "
                f"{len(columns)} columns, though a whole carcass feeds a random team "
                "that shares a kill twice over and cannot leave the arena identical. "
                "The arm is being replayed under the damage-weighted split: a probe "
                "that resolves carcass=None reads exactly this, and every column "
                "below is then two arms measured in the reference arena"
            )
            print(
                f"  {tag:>13}: {len(differing)} of {len(columns)} columns differ, "
                "which is the energy half of the treatment reaching the arena with no "
                "policy at all: a random team that shares a kill is now fed twice."
            )
            print(f"                 differ: {', '.join(differing)}")
            for key in ("kills/200 steps", "victims", "encircle spread deg"):
                print(
                    f"                 {key:>22} {reference[key]:10.4f} -> "
                    f"{here[key]:10.4f}"
                )


def directions(levels: dict[str, dict]) -> None:
    """Print the paired-seed direction verdict for each one-variable comparison.

    Paired by seed: seed *i* of an arm and seed *i* of the reference share a training
    seed, so the sign of the difference is a within-seed reading. Three seeds cannot
    carry a significance test and two conclusions have been retracted in this repository
    for over-claiming, so what is printed is direction agreement and the spread.
    """
    print()
    print("=== direction, paired by seed, one variable per comparison, no p-values ===")
    print(
        "  carcass_lean moves the reward rule with energy held bit-identical; carcass "
        "moves the reward rule and the carcass energy together."
    )
    for key in ("killers/kill (cyc)", "share of victims 2+") + (
        "encircle spread deg",
        "share of pairs >90 deg",
        "kills/200 steps",
    ):
        print(f"  {key}")
        for label, tag in COMPARISONS:
            if tag not in levels:
                continue
            verdict = direction(
                [reading[key] for reading in levels[REFERENCE[0]]["behaviour"]],
                [reading[key] for reading in levels[tag]["behaviour"]],
            )
            print(f"    {label:>36} intent -> {tag:<14}{verdict}")


def capture_shares(level: dict) -> list[dict[str, float]]:
    """Return the capture term's size in Predator return, per seed, three ways.

    Measured on the same held-out layouts as everything else, sampling actions the way
    the trainer's own evaluation does, so the figures are comparable with
    ``summary.json``'s returns rather than with a deterministic replay of them.

    **The share of NET return is not reportable in this arena and is returned anyway,
    to show why.** Roughly 3.4 of 4 Predators starve per episode at the default, so net
    Predator return sits within a point of zero and can be either sign: dividing by it
    gives **-261.5%, -277.9% and +311.8%** on the three seeds of the reference arm and
    **-1135.9%** on ``carcass_lean`` seed2, which is a measurement of a denominator
    crossing zero and nothing else. Those figures are printed per seed by
    :func:`degenerate_watch` rather than quoted here alone, because the three this
    docstring used to carry (-76 / -262 / +312) were wrong and nothing re-measured them.

    So the column this report reads is ``capture per predator-episode`` -- the absolute
    points the capture term paid -- beside its share of **gross positive** reward, which
    is the sum of the positive components and cannot collapse. Read the absolute one:
    the gross-positive share is nearly degenerate, 98.4-99.4% on every arm, because with
    both proximity coefficients priced at 0.0 there is almost nothing else positive in a
    Predator's reward for capture credit to be a share *of*.
    ``scripts/reward_decomposition`` carries the same warning in its own header and
    reports both denominators for the same reason.
    """
    readings: list[dict[str, float]] = []
    for run in level["runs"]:
        config = resolve_env_config(run)
        policies = load_team_policies(run)
        torch.manual_seed(0)
        environment = build_env(run)
        tally = Decomposition(
            {obs.PREDATOR: config.num_predators, obs.PREY: config.num_prey}
        )
        rng = np.random.default_rng(0)
        for seed in EVAL_SEEDS:
            decompose_episode(environment, tally, policies, seed, rng, sample=True)
        environment.close()
        roster = max(tally.rosters[obs.PREDATOR], 1)
        episodes = max(tally.episodes, 1)
        net = tally.net[obs.PREDATOR] / roster / episodes
        gross = tally.gross_positive[obs.PREDATOR] / roster / episodes
        capture = tally.totals[obs.PREDATOR]["capture"] / roster / episodes
        readings.append(
            {
                "capture per predator-episode": capture,
                "% of gross positive": (
                    100.0 * capture / gross if gross else float("nan")
                ),
                "net per predator-episode": net,
            }
        )
    return readings


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the report."""
    parser = argparse.ArgumentParser(description="Report Milestone 7's carcass arms.")
    parser.add_argument(
        "--premise",
        action="store_true",
        help="Measure the arithmetic in the arena and stop. Needs no trained arm.",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Treatment arms to report, e.g. --tags carcass. Omit for both.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Measure the premises, then every arm against the M6 reference arm."""
    arguments = build_arg_parser().parse_args(argv)
    period = strike_period()
    print_premise(period, premise(period["gap between landings"]))
    if arguments.premise:
        return 0

    wanted = arguments.tags or [tag for tag, _, _ in ARMS]
    print()
    levels: dict[str, dict] = {}
    for tag, parameter, values in (REFERENCE,) + ARMS:
        if tag not in wanted and tag != REFERENCE[0]:
            continue
        levels[tag] = read_arm(tag, parameter, values)
        print(f"read {tag:>13} from {parameter.run_dir(tuple(values))}", flush=True)
    shares = {tag: capture_shares(level) for tag, level in levels.items()}
    geometric = uniform_encirclement_reference(levels[REFERENCE[0]]["runs"][0])

    provenance(levels)
    reference_reproduces(levels[REFERENCE[0]])
    payout(levels)
    credit_floor(levels)
    joint_kills(levels)
    encirclement(levels, geometric)
    degenerate_watch(levels, shares)
    control_cross_check(levels)
    directions(levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
