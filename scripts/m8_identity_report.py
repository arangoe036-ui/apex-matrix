"""Milestone 8: can four Predators coordinate once they can tell themselves apart?

**The last coordination experiment**: the question closes here
whatever this finds. Nine mechanisms have failed: a proximity reward, damage sharing,
visible wounds, a priced swing, more time, a chase asymmetry, concealment, a teammate's
readable motion, and a carcass that feeds every contributor in full. Every one of them
changed the world. What none of them touched is that ``MAPPOTrainer`` keeps **one actor
per team**, so all four Predators are the same function of their own observation and
cannot hold complementary roles in the same moment, and encirclement is a division
of labour.

**Two arms, one variable per comparison.**

* ``runs/m8_identity`` against frozen ``runs/m6_intent`` -- the shipped default
  arena, so the only difference is that a Predator knows which Predator it is.
* ``runs/m8_identity_carcass`` against frozen ``runs/m7_carcass_lean`` -- undivided
  capture credit with the old energy arithmetic, which is the only rule measured to give
  a pair a real marginal advantage (2.00x), and therefore the arm where differentiation
  would have something to pay for.

**Why the baselines are frozen and the controls are not.** M8.1 widened the observation
to 144, so both baselines' weights are refused by name and their trained columns come
from ``scripts/m8_frozen_m7.py``, measured before the change. Their uniform-random
controls are a different matter: a random policy reads no observation and ``build_env``
needs no weights, so they are re-measured at 144 and must reproduce the frozen 136-wide
figures **bit for bit**. That is asserted three ways in :func:`control_cross_check` and
it is the one cross-check this milestone has across the width change.

**M8.2 is mandatory and it comes first in the output.** An arm that trained with a
mechanism the policy ignores has not tested it. The reading is unusually direct here:
feed one observation with different identity one-hots and measure how far the commanded
action moves. If that is ~0 the network ignored identity, the arm tested nothing, and
*that* is the finding -- the coordination columns below it are then not evidence about
identity at all. It is reported beside three ablations of channels whose value is not in
question, measured in the same pass.

Run: ``python -m scripts.m8_identity_report``, or ``--premise`` for the arena readings
alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from scripts.m3d_cost_report import CONTROL_DRAWS
from scripts.m3d_cost_sweep import PARAMETERS, SEEDS
from scripts.m5_hare_report import MIN_VICTIMS
from scripts.m8_freeze import (
    CONTEXT,
    ENCIRCLEMENT,
    JOINT,
    read_arm,
    sensor_groups,
)
from scripts.tuning_report import direction
from scripts.viewer_behaviour_probe import (
    ENCIRCLE_RADIUS,
    EVAL_SEEDS,
    SLOT_STATS,
    WIDE_SPREAD_DEG,
    slot_readings,
)
from src.envs import observation as obs
from src.envs.core_env import ApexMatrixEnv
from src.visualization.run_loader import (
    _config_section,
    resolve_env_config,
    resolve_identity_config,
)

IDENTITY = PARAMETERS["identity"]
# Each arm and the frozen Milestone 7 arm it differs from in exactly one thing:
# whether a Predator can tell which Predator it is. Fixed here, not chosen after.
COMPARISONS = (
    ("the shipped default arena", "identity", "intent"),
    ("undivided credit, old energy", "identity_carcass", "carcass_lean"),
)


def _identity_slots() -> np.ndarray:
    """Return the observation indices of the identity one-hot."""
    return obs.IDENTITY_START + np.arange(obs.IDENTITY_DIM)


def identity_spreads(hunters: int) -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
    """Return the relabelling M8.2 measures: the same observation as each other slot.

    One variant per Predator slot that actually exists, not per one-hot column: the
    block is 8 wide because the Prey team is 8, and asking what the network would do as
    predator 6 is asking about an agent the arena never builds.

    This is the reading that matters, and blanking cannot substitute for it. A network
    that read the block only as "there is a one somewhere" would move under blanking and
    not move at all under relabelling, and it is relabelling that decides whether four
    agents can behave differently in the same situation.
    """
    columns = _identity_slots()
    eye = np.eye(obs.IDENTITY_DIM, dtype=np.float32)
    return {"identity": (columns, [eye[slot] for slot in range(hunters)])}


def premise() -> dict[str, float]:
    """Measure this milestone's two premises in the arena rather than quoting them.

    Swap two Predators' entire physical state. The **set** of animals in the arena is
    unchanged, so every distance, bearing, beam and global signal that predator_0 now
    reads is exactly what predator_1 read before the swap, and any float that differs is
    a float that says *which agent this is* rather than what the world looks like.

    Read the two numbers together, as Milestone 6's premise pair was read:

    * **observation floats moved** was 0 before M8.1 -- two Predators in each other's
      situation were the same input to the same network, so a chaser and a blocker were
      not merely unlearned but unrepresentable. It should now be exactly 2, both inside
      the identity block, because a one-hot swap moves two cells.
    * **critic cells moved** was already nonzero and still is: ``build_global_state``
      lays the roster out in fixed slot order, so identity is implicit there. The claim
      that the critic needs no change is therefore confirmed rather than assumed.

    Measured on both observation paths, because a channel added to one and not the other
    is a class of defect this project has already paid for.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=64)
    environment.reset(seed=0)
    world = environment.world
    rng = np.random.default_rng(0)
    for array, low, high in (
        (world.velocities, -6.0, 6.0),
        (world.health, 20.0, 100.0),
        (world.energy, 20.0, 100.0),
        (world.stamina, 20.0, 100.0),
    ):
        array[:] = rng.uniform(low, high, size=array.shape).astype(np.float32)
    agents = list(environment.agents)
    left = world.agent_index["predator_0"]
    right = world.agent_index["predator_1"]

    before = {
        "batched": obs.build_observations(world, agents)["predator_1"].copy(),
        "reference": obs.build_observation("predator_1", world).copy(),
    }
    before_state = obs.build_global_state(world).copy()
    for array in (
        world.positions,
        world.velocities,
        world.orientations,
        world.stamina,
        world.health,
        world.energy,
        world.cooldown,
        world.steps_since_struck,
    ):
        array[[left, right]] = array[[right, left]]
    after = {
        "batched": obs.build_observations(world, agents)["predator_0"],
        "reference": obs.build_observation("predator_0", world),
    }
    state_cells = np.flatnonzero(before_state != obs.build_global_state(world))
    moved = {
        path: np.flatnonzero(before[path] != after[path])
        for path in ("batched", "reference")
    }
    assert np.array_equal(moved["reference"], moved["batched"]), (
        "the two observation paths disagree about which floats an identity swap moves: "
        f"{moved['reference']} against {moved['batched']}"
    )
    identity = _identity_slots()
    changed = moved["batched"]
    environment.close()
    return {
        "observation floats moved": float(changed.size),
        "of them in the identity block": float(np.intersect1d(changed, identity).size),
        "outside the identity block": float(np.setdiff1d(changed, identity).size),
        "identity floats in the vector": float(identity.size),
        "critic cells moved": float(state_cells.size),
        "observation width": float(obs.OBS_DIM),
    }


def print_premise(reading: dict[str, float]) -> None:
    """Print the premise readings and say what they were before this milestone."""
    print("=== the premises, measured in the arena and not quoted ===")
    print(
        "  Two Predators' entire physical state is swapped. The set of animals in the "
        "arena is unchanged, so any float that differs says WHICH AGENT THIS IS rather "
        "than what the world looks like."
    )
    for key, value in reading.items():
        print(f"  {key:32s}{value:10.0f}")
    assert reading["outside the identity block"] == 0.0, (
        "swapping two teammates moved a float outside the identity block, so something "
        "in the observation depends on a row index rather than on the world: "
        f"{reading['outside the identity block']:.0f} floats"
    )
    assert reading["critic cells moved"] > 0.0, (
        "the centralized state did not move under a slot swap, so identity is NOT "
        "implicit in the critic and the claim that it needs no change is false"
    )
    if reading["observation floats moved"] == 0.0:
        print(
            "  The channel is absent: two Predators in each other's situation are the "
            "same input to the same network, so a chaser and a blocker are not "
            "unlearned but unrepresentable. This is the pre-Milestone-8 arena."
        )
    else:
        print(
            "  The channel is present: "
            f"{reading['observation floats moved']:.0f} floats move under the swap and "
            f"all {reading['of them in the identity block']:.0f} of them are identity "
            "cells, which is what a one-hot swap moves. The critic "
            f"moves in {reading['critic cells moved']:.0f} cells, as it already did "
            "before this milestone -- build_global_state lays the roster out in fixed "
            "slot order, so identity was implicit there all along and needed no change."
        )


# What Milestone 9 added to the observation, as arithmetic rather than as the number
# 11: one extra field on each of the eight ranked neighbour slots -- that neighbour's
# sex, without which a mate cannot be told from a rival -- plus the three appended
# floats for the agent's own sex, pregnancy and gestation progress. Derived from the
# live constants, so it moves with them and cannot drift into a stale literal.
M9_WIDENING = 2 * obs.NEIGHBORS_PER_TEAM + obs.REPRO_DIM


def check_frozen(frozen: dict) -> None:
    """Refuse a comparison across a change in the instrument, and pin the width gap.

    The frozen arms were measured at another observation width -- that is the point of
    them -- but they must have been measured with the same *instrument*. A radius or a
    threshold changed since the freeze would make the reference column a different
    quantity wearing the same name, which is the failure this project has already made
    twice, on ``killers per kill`` and on ``P(fire | prey in wedge)``.

    The width gap is asserted as arithmetic rather than as two literals, and it now has
    **two** terms rather than one. 144 - 136 was exactly ``IDENTITY_DIM``; Milestone 9
    then widened the vector again, in two places -- a sixth field per ranked neighbour
    (that neighbour's sex) and three appended reproduction floats -- so the gap this
    build must show is ``IDENTITY_DIM + M9_WIDENING`` and nothing else. A third widening
    landing beside those fails here instead of quietly reusing a reference column from a
    different arena.

    Note what this means for the frozen arms: they are now **two** milestones
    unrepeatable rather than one, and no run in ``runs/`` can be re-measured to close
    either gap. That is the same statement the module has always made, with one more
    term in it.
    """
    for key, live in (
        ("encircle radius", float(ENCIRCLE_RADIUS)),
        ("wide spread deg", float(WIDE_SPREAD_DEG)),
        ("eval layouts", len(list(EVAL_SEEDS))),
        ("control draws", CONTROL_DRAWS),
    ):
        assert frozen[key] == live, (
            f"the frozen Milestone 7 figures used {key}={frozen[key]} and "
            f"this build measures {live}: the reference column and the live column are "
            "not the same quantity, and no trained figure in runs/ can be re-measured "
            "to fix it"
        )
    assert frozen["seeds"] == list(SEEDS), frozen["seeds"]
    widened = frozen["observation width"] + obs.IDENTITY_DIM + M9_WIDENING
    assert widened == obs.OBS_DIM, (
        f"the frozen column was measured at {frozen['observation width']} floats and "
        f"this build is {obs.OBS_DIM} wide, a gap of "
        f"{obs.OBS_DIM - frozen['observation width']} against an identity block of "
        f"{obs.IDENTITY_DIM} and a Milestone 9 widening of {M9_WIDENING}. Something "
        "other than those two moved the width, so the comparison is not one variable"
    )


def read_identity_arm(tag: str, values) -> dict:
    """Measure one identity arm, including the relabelling M8.2 turns on.

    ``read_arm`` is Milestone 8's freeze code and does the ecosystem, behavioural,
    per-slot and blanking work; this adds the two measurements that only exist once the
    channel does, and asserts the arm really carries it.

    Both readings of the identity block are taken here: the relabelling M8.2 asks for,
    and the **blanking** that goes in the same column as the three yardsticks. The
    blanked group is added to :func:`~scripts.m8_freeze.sensor_groups` rather than
    living there, because a 136-wide arm has no identity block to blank and the freeze
    code runs on those.
    """
    runs = [f"{IDENTITY.run_dir(values)}/seed{seed}" for seed in SEEDS]
    identity = resolve_identity_config(runs[0])
    assert identity.visible, (
        f"{runs[0]} records no visible identity channel, so this arm is its own "
        f"control: {identity}"
    )
    hunters = resolve_env_config(runs[0]).num_predators
    level = read_arm(
        tag,
        IDENTITY,
        values,
        identity_spreads(hunters),
        dict(sensor_groups(), identity=_identity_slots()),
    )
    level["identity"] = identity
    level["hunters"] = hunters
    return level


def provenance(levels: dict[str, dict], frozen: dict) -> None:
    """Print where each column comes from, and assert the comparisons are one
    variable."""
    print("=== where each column comes from ===")
    print(
        f"  live arms at {obs.OBS_DIM} floats, frozen baselines at "
        f"{frozen['observation width']:.0f}, {len(list(EVAL_SEEDS))} held-out layouts "
        f"x {len(list(SEEDS))} seeds, {CONTROL_DRAWS} uniform-random draws per arm on "
        "the "
        "same layouts."
    )
    print(
        "  runs/m6_intent and runs/m7_carcass_lean are NEVER loaded: M8.1 appended an "
        "identity one-hot and their weights are 136 wide. Their trained columns come "
        "from scripts/m8_frozen_m7.py, measured before the change. Their random "
        "controls ARE re-measured here, because a random policy reads no observation."
    )
    for tag, level in levels.items():
        recorded = _config_section(Path(level["runs"][0]), "identity")
        print(
            f"  {tag:>19}  {level['runs'][0]:<28} identity block "
            f"{'absent' if recorded is None else recorded}  -> {level['identity']}"
        )
    for label, live, reference in COMPARISONS:
        if live not in levels:
            continue
        arm = levels[live]
        frozen_arm = frozen["arms"][reference]
        assert arm["layouts"] == frozen_arm["layouts"], (
            f"{live} was evaluated on {arm['layouts']} layouts and {reference} on "
            f"{frozen_arm['layouts']}, so the two columns are not the same episodes"
        )
        print(
            f"  {label:>29}: {live} against frozen {reference}, "
            f"{arm['layouts'][0]} eval layouts each"
        )


def control_cross_check(levels: dict[str, dict], frozen: dict) -> None:
    """Assert every live control reproduces its frozen partner's, bit for bit.

    **The one cross-check available across the width change, and it is exact.** A
    uniform-random policy ignores the observation entirely, so widening the observation
    cannot touch it: each identity arm shares its Milestone 7 partner's arena, its
    held-out layouts and its five action draws, which makes the two controls the same
    sixty episodes computed twice, once at 136 floats and once at 144. Every column must
    agree to the last bit.

    Three directions rather than Milestone 6's one:

    1. each arm's own control against its frozen partner's -- the width change,
    2. the frozen baseline's control **re-measured today at 144** against the frozen
       136-wide figure, which needs no weights and so is still runnable,
    3. the two arms' controls against each other, since ``carcass_share`` 0.0 leaves the
       energy arithmetic bit-identical and undivided credit is unreadable by a policy
       that cannot read anything.

    **What buys the extra two is that ``build_env`` needs no weights** -- not
    ``resolve_identity_config`` returning ``visible=False`` for an absent block, which
    is what this docstring claimed until the M8.6 remediation measured it. Patch the
    resolver to ``visible=True`` and the control is identical on every column, because a
    uniform-random policy cannot read the channel. The inversion is right for another
    reason: an absent block factually describes a run trained with no channel, and
    resolving it to the shipped default would label every pre-M8 run an identity arm. It
    is kept for that one, with the hardening ``resolve_identity_config`` now carries.

    That is worth asserting rather than admiring. If any of them disagrees, then either
    the arms are not the pair they are filed as -- which makes the whole comparison a
    two-variable one -- or the instrument moved since the freeze, which makes the
    reference column a different quantity under the same name. Neither would be visible
    in any other column, because the treatment arm has nothing to be compared against
    but this. Milestone 7's audit found exactly this guard **printing** where it should
    have raised.
    """
    print()
    print(f"=== the random control at {obs.OBS_DIM} against the frozen 136 ===")
    columns = ENCIRCLEMENT + JOINT + CONTEXT
    for label, live, reference in COMPARISONS:
        if live not in levels:
            continue
        here = levels[live]["behaviour control"]
        there = frozen["arms"][reference]["behaviour control"]
        for key in columns:
            assert here[key] == there[key], (
                f"the random control of {live} does not reproduce {reference}'s on "
                f"{key!r}: {here[key]!r} against {there[key]!r}. Either the arms are "
                "not the same arena, or the instrument moved since the freeze"
            )
        slots_agree(
            f"the random control of {live}",
            levels[live]["slots control"],
            f"frozen {reference}'s",
            frozen["arms"][reference]["slots control"],
        )
        print(
            f"  {label:>29}  {live} against frozen {reference}: all "
            f"{len(columns)} identical to the last bit, and so are all "
            f"{len(SLOT_STATS) * len(SLOT_COLUMNS)} per-slot cells, e.g. encirclement "
            f"{here['encircle spread deg']!r} over {here['encircle pairs']:.0f} pairs"
        )


# Every column of a per-slot block that is a reading rather than a label. ``per slot``
# is a list and compares element-wise; the two counts are integers and are in here
# because a control that agreed on the ratios while disagreeing on the cell counts would
# be a different sample reaching the same figure.
SLOT_COLUMNS = (
    "per slot",
    "spread",
    "slot share of variance",
    "role agreement",
    "cells",
    "role pairs",
)


def slots_agree(label: str, here: dict, against: str, there: dict) -> None:
    """Assert two per-slot blocks are one reading computed twice, cell by cell.

    The per-slot block is what this milestone is named for and it was **not** in the
    width cross-check until the M8.6 remediation: the fifteen behavioural columns were
    asserted bit-identical while the four statistics the differentiation table is read
    off went unchecked across the same width change. A uniform-random policy reads no
    observation, so every one of them must agree exactly.

    ``nan`` counts as agreeing with ``nan``: it is this instrument's reading for a
    denominator that was empty, so two identical measurements produce it in the same
    cells and a guard that treated it as a difference would fire on a column that has
    nothing in it in both.
    """
    for stat in SLOT_STATS:
        for column in SLOT_COLUMNS:
            assert _same(here[stat][column], there[stat][column]), (
                f"{label} per-slot reading does not reproduce {against} on {stat!r} "
                f"{column!r}: {here[stat][column]!r} against "
                f"{there[stat][column]!r}. A random policy cannot read the identity "
                "channel, so this must be exact"
            )


def _same(left, right) -> bool:
    """Return whether two per-slot readings are equal, counting ``nan`` as a value."""
    if isinstance(left, list) or isinstance(right, list):
        return len(left) == len(right) and all(
            _same(this, that) for this, that in zip(left, right)
        )
    if np.isnan(left) and np.isnan(right):
        return True
    return bool(left == right)


def control_reproduces(frozen: dict) -> None:
    """Re-measure each frozen baseline's own control at 144 and assert it reproduces.

    Direction 2 of the cross-check above, and the half Milestone 6 could not run. It
    needs no weights: ``collect_control`` builds the arena from the run's saved config
    and acts uniformly at random, so the only thing the width change could touch is the
    observation nobody reads. Anything but equality here would mean the arena the frozen
    figures were taken in is not the arena that config describes today.

    The per-slot block is checked here too, on the same probe and for the same reason it
    is checked in the direction above: it is the block this milestone is read off and it
    was outside every cross-check until the M8.6 remediation.
    """
    from scripts.m3d_cost_report import collect_control
    from scripts.tuning_report import behaviour, probe_counts

    print()
    print(
        "=== the frozen baselines' own controls, re-measured at 144 without weights ==="
    )
    columns = ENCIRCLEMENT + JOINT + CONTEXT
    for _, _, reference in COMPARISONS:
        arm = frozen["arms"][reference]
        run = arm["runs"][0]
        if not Path(run, "summary.json").is_file():
            print(f"  {reference:>13}  {run} absent on this machine, not checked")
            continue
        assert not resolve_identity_config(run).visible, (
            f"{run} resolves to a visible identity channel, so its control would be "
            "measured in an arena its own policies never saw"
        )
        probe = collect_control(run)
        measured = behaviour(probe_counts(probe), 1.0)
        for key in columns:
            assert measured[key] == arm["behaviour control"][key], (
                f"{reference}'s control does not reproduce its frozen {key!r}: "
                f"{measured[key]!r} against {arm['behaviour control'][key]!r}. "
                "A random "
                "policy cannot read the identity channel, so this must be exact"
            )
        slots_agree(
            f"{reference}'s control re-measured at {obs.OBS_DIM}",
            slot_readings(probe.slots),
            "its frozen",
            arm["slots control"],
        )
        print(
            f"  {reference:>13}  all {len(columns)} columns identical to the last bit, "
            f"and all {len(SLOT_STATS) * len(SLOT_COLUMNS)} per-slot cells with them, "
            f"e.g. encirclement {measured['encircle spread deg']!r}"
        )


def spawn_floor(levels: dict[str, dict], frozen: dict) -> None:
    """Assert the position control is a property of the layouts and not of the policy.

    The spawn floor is read at step 0, where no action has had an effect. Spawn
    positions
    depend only on the layout seed, and every arm, every seed and every control draw
    runs
    the identical twelve layouts -- so the per-slot spawn means must be identical across
    all of them. If they are not, the arms are not being compared on the same layouts
    and
    the position control is measuring something else.
    """
    print()
    print("=== the position control: per-slot spawn geometry, step 0 only ===")
    reference = frozen["arms"][COMPARISONS[0][2]]["slots control"]
    for stat in ("slot prey gap m", "slot ally gap m"):
        expected = reference[stat]["spawn per slot"]
        for source, block in _every_slot_block(levels, frozen):
            found = block[stat]["spawn per slot"]
            assert found == expected, (
                f"{source} reads a different spawn geometry on {stat!r}: {found} "
                f"against {expected}. Every arm and every control draw runs the same "
                "twelve layouts, so this cannot differ"
            )
        print(
            f"  {stat:18s} per slot "
            + "  ".join(f"{value:7.3f}" for value in expected)
            + f"   spread {reference[stat]['spawn spread']:7.4f}  (identical in every "
            "arm and every control)"
        )
    for stat in ("slot speed m/s",):
        spawn = reference[stat]["spawn per slot"]
        assert all(value == 0.0 for value in spawn), spawn
        print(
            f"  {stat:18s} identically 0 at step 0 -- the world starts at rest, so "
            "column has no position control and none is claimed"
        )


def _every_slot_block(levels: dict[str, dict], frozen: dict):
    """Yield ``(label, slot readings)`` for every arm, control and frozen baseline."""
    for tag, level in levels.items():
        yield f"{tag} (pooled)", level["slots pooled"]
        yield f"{tag} (control)", level["slots control"]
    for tag, arm in frozen["arms"].items():
        yield f"frozen {tag} (pooled)", arm["slots pooled"]
        yield f"frozen {tag} (control)", arm["slots control"]


def ablation(levels: dict[str, dict], frozen: dict) -> None:
    """M8.2: did the mechanism fire? Print this before any coordination column.

    Two readings of the identity block and they answer different questions. ``across
    identity`` is the decisive one: hold the observation fixed, write each Predator
    slot's one-hot into it in turn, and take the mean pairwise absolute change in the
    deterministic action. ``without identity`` blanks the block instead, which a network
    reading it as "somebody is here" would also move under.

    Beside them, three ablations of channels whose value is not in question, measured in
    the same pass on the same arms: the neighbour distances a Predator has always chased
    on, the health field that makes a wound visible, and the motion channels Milestone 6
    added. Milestone 6 measured 0.060-0.073, 0.171-0.199 and 0.060-0.082 for those, and
    the frozen row below re-measures them on the very arms this milestone compares
    against, so the identity figure sits beside numbers taken by the same instrument
    rather than beside quoted ones.

    **If ``across identity`` is ~0 the arm tested nothing.** The network then ignored
    the
    channel, and the coordination columns further down are not evidence about identity
    --
    they are evidence about a shared network that had identity available and did not use
    it, which is a different finding and must be reported as one.
    """
    print()
    print("=== M8.2: did the mechanism fire? ===")
    keys = (
        "d|action| across identity",
        "d|action| without identity",
        "d|action| without distance",
        "d|action| without health",
        "d|action| without motion",
    )
    header = "".join(f"{key.replace('d|action| ', ''):>22}" for key in keys)
    print(f"{'arm':>19}{header}{'steps':>9}")
    for _, live, reference in COMPARISONS:
        for tag, block in (
            (f"frozen {reference}", frozen["arms"][reference]["sensitivity"]),
            (live, levels.get(live, {}).get("sensitivity")),
        ):
            if block is None:
                continue
            cells = "".join(
                f"{block[key]:22.4f}" if key in block else f"{'--':>22}" for key in keys
            )
            print(f"{tag:>19}{cells}{block['ablated steps']:9.0f}")
    print(
        "  '--' is a channel that did not exist in that arena, and after the M8.6 "
        "remediation it appears on the frozen rows only: they were measured at 136 "
        "floats, where there is no identity block to blank or to relabel. Both live "
        "readings are filled -- relabelling is M8.2's question and blanking is the "
        "yardsticks' -- and a live '--' would mean a channel not measured, which the "
        "legend would then be describing wrongly."
    )


def differentiation(levels: dict[str, dict], frozen: dict) -> None:
    """M8.3: do the slots actually differentiate, and does a slot hold its role?

    **Read per seed.** The M8.6 remediation reversed this milestone's differentiation
    finding and the whole of the reversal is here: three seeds are three independently
    trained policies, nothing makes slot 2 the blocker in all of them, and pooling the
    per-(episode, slot) cells across them averages the roles away. A hand-written,
    perfectly specialised chaser/blocker run three times with the slot-to-role map
    permuted reads 0.9997 0.9996 0.9997 per seed and **0.1096 pooled**. The arms are the
    same shape: ``m8_identity``'s strike rate is 0.1799 0.0974 0.2449 per seed and
    0.0088 pooled, so the figure this table used to print was 11x to 28x smaller than
    every seed that produced it. The pooled row is printed first, labelled, and is not a
    lower bound.

    **And the control is read one draw at a time.** ``slot share of variance`` is an
    eta-squared, whose null falls with the number of cells: measured through this code
    over 3,000 noise draws, one seed's 48 cells give 0.0638, an arm's pooled 144 give
    0.0205 and the pooled control's 240 give 0.0128. Putting a 144-cell arm beside a
    240-cell control compared two samples whose nulls are 1.6x apart before any signal
    exists. :func:`~scripts.m4_time_report.control_probes_by_draw` supplies five 48-cell
    draws instead, :func:`check_matched_control` asserts the sizes really match, and the
    count printed under ``>ctrl`` is how many of the three seeds clear the largest draw.

    Three columns per statistic and none of them answers the others' question.

    * **spread** is the range of the four per-slot means, in the statistic's own units,
      with the fraction of the mean beside the pooled figure -- a trained team runs at
      twice the control's speed and a proportional spread would scale with the level.
    * **slot share of variance** is the between-slot sum of squares over the total
      across the per-(episode, slot) cells.
    * **role agreement** is whether a pair of slots keeps its ordering across the halves
      of its own overlap window. Chance is 0.5 for an exchangeable process and **the
      control is the reference, not 0.5**: a drifting agent persists in space for
      reasons that have nothing to do with a role, and the random control agrees with
      itself 0.79-0.87 of the time on the spatial columns.

    The per-seed role-pair counts are printed beside them because they are small -- tens
    of pair-observations per seed -- and a shift measured on 16 of them is not the same
    claim as one measured on 44.

    Differentiation without coordination would itself be informative: it would mean they
    *can* specialise and specialisation is not what was missing. That is what this table
    now says.
    """
    print()
    print(
        "=== M8.3: between-slot differentiation, per seed against a matched control ==="
    )
    print(
        "  Per seed, because pooling cancels the effect: three seeds are three "
        "independently trained policies and nothing makes slot 2 the blocker in all of "
        "them. A perfectly specialised chaser/blocker run three times with the "
        "slot-to-role map permuted reads 0.9997 0.9996 0.9997 per seed and 0.1096 "
        "pooled -- quoted from the M8.6 remediation, and reproduced at 0.9999 against "
        "0.1101 by tests/test_m8_identity.py, which is committed. The pooled row below "
        "is what this table used to report and it is attenuated "
        "toward the null by that permutation -- it is NOT a lower bound."
    )
    print(
        f"  The matched control is the same {CONTROL_DRAWS} uniform-random draws of "
        f"the same {len(list(EVAL_SEEDS))} layouts, read ONE DRAW AT A TIME, so a "
        "48-cell arm-seed reading meets 48-cell draws. Its own row prints the five "
        "draws' range and, under '>ctrl', the max each arm's count is taken against."
    )
    for tag, level, draws in _slot_rows(levels, frozen):
        check_per_seed(tag, level)
        if draws:
            check_matched_control(level, draws)
    for stat in SLOT_STATS:
        print(f"  {stat}")
        _print_pooled_rows(levels, frozen, stat)
        _print_seed_rows(levels, frozen, stat)
        _print_spawn_note(levels, frozen, stat)
    _print_differentiation_verdict(levels, frozen)


# The three columns of a per-slot block that carry a finding, in the order they are
# argued. ``spread`` is in the statistic's own units and the other two are ratios.
SLOT_READINGS = ("spread", "slot share of variance", "role agreement")
# The two statistics the step-0 spawn spread is a position control for. Speed is
# identically 0 at step 0 because the world starts at rest, and the step-0 strike rate
# is a real first action rather than anything a spawn position did -- see ``SlotStats``.
POSITIONAL = ("slot prey gap m", "slot ally gap m")


def _slot_rows(levels: dict[str, dict], frozen: dict):
    """Yield ``(label, level, matched control draws)`` in comparison order.

    The matched control comes from the **live** arm of each comparison and is used for
    its frozen partner's rows too. That is not a substitution: the two controls are
    asserted to be one reading computed twice, in :func:`control_cross_check`, per-slot
    cell by per-slot cell. The frozen module holds no per-draw decomposition of its own
    because ``read_arm`` did not produce one when it was written.
    """
    for _, live, reference in COMPARISONS:
        draws = levels[live].get("control slots by draw") if live in levels else None
        yield f"frozen {reference}", frozen["arms"][reference], draws
        if live in levels:
            yield live, levels[live], draws


def check_per_seed(tag: str, level: dict) -> None:
    """Assert this table can be printed per seed, which M8.6 requires of every table.

    The honest asymmetry in this milestone: M8.6 required per-seed values
    always, and the differentiation table was the single table that lacked them. That
    omission is what hid a pooled figure 11x to 28x smaller than every seed behind it,
    for a whole milestone. So the requirement is a guard rather than a habit, and it is
    checked on the frozen rows too -- the frozen module has carried per-seed slot
    readings since the freeze and nothing read them either.
    """
    seeds = len(list(SEEDS))
    assert len(level["slots"]) == seeds, (
        f"{tag} carries {len(level['slots'])} per-seed slot readings for {seeds} "
        "seeds, so the differentiation table could only be printed pooled -- the "
        "M8.6 defect that reversed this milestone's differentiation finding"
    )
    assert len(level["behaviour"]) == seeds, (
        f"{tag} carries {len(level['behaviour'])} per-seed behavioural readings for "
        f"{seeds} seeds"
    )


def check_matched_control(level: dict, draws: list[dict]) -> None:
    """Assert an arm-seed reading and a control draw are the same number of cells.

    The defect this exists for shipped: a 144-cell pooled arm figure printed against a
    240-cell control, whose nulls are 1.6x apart with no signal in either. The sizes
    are integers -- twelve layouts by four slots -- so this is ``==``, not a tolerance.
    """
    for stat in SLOT_STATS:
        seeds = sorted(seed[stat]["cells"] for seed in level["slots"])
        sizes = sorted(draw[stat]["cells"] for draw in draws)
        assert set(seeds) == set(sizes) and len(set(seeds)) == 1, (
            f"the matched control is not matched on {stat!r}: arm-seed readings cover "
            f"{seeds} cells and the control draws {sizes}. An eta-squared over one "
            "sample size is not a reference for another, which is the M8.6 defect this "
            "control exists to remove"
        )


def slot_verdict(level: dict, draws: list[dict] | None, stat: str, column: str) -> dict:
    """Return one column's per-seed readings and how many clear the matched control.

    Per seed always, which M8.6 required of every table and which this is the one table
    that lacked. The values were already in ``level["slots"]`` -- ``read_level`` has
    stored them since M8.3 -- and nothing printed them, which is what hid the pooling
    defect for a whole milestone.
    """
    per_seed = [seed[stat][column] for seed in level["slots"]]
    if not draws:
        return {
            "per seed": per_seed,
            "control max": float("nan"),
            "above": 0,
            "verdict": "--",
        }
    ceiling = _highest([draw[stat][column] for draw in draws])
    above = sum(1 for value in per_seed if value > ceiling)
    return {
        "per seed": per_seed,
        "control max": ceiling,
        "above": above,
        "verdict": f"{above}/{len(per_seed)}",
    }


def _highest(values: list[float]) -> float:
    """Return the largest finite value, or ``nan`` if there is none.

    ``nan`` rather than a silent 0.0: a control draw with no valid sample must not
    become a threshold every arm clears.
    """
    finite = [value for value in values if not np.isnan(value)]
    return max(finite) if finite else float("nan")


def _lowest(values: list[float]) -> float:
    """Return the smallest finite value, or ``nan`` if there is none."""
    finite = [value for value in values if not np.isnan(value)]
    return min(finite) if finite else float("nan")


def _relative(block: dict) -> float:
    """Return the between-slot spread as a fraction of the mean over live slots."""
    means = [value for value in block["per slot"] if not np.isnan(value)]
    level = float(np.mean(means)) if means else float("nan")
    return block["spread"] / level if level else float("nan")


def _print_pooled_rows(levels: dict[str, dict], frozen: dict, stat: str) -> None:
    """Print the pooled-over-seeds row, labelled as the attenuated reading it is."""
    print(
        f"    {'arm':>19}{'per slot, pooled':>36}{'spread':>10}{'/mean':>9}"
        f"{'slot var':>10}{'role agree':>12}{'pairs':>8}{'cells':>8}"
        "   <- pooled, attenuated"
    )
    for tag, level, _ in _slot_rows(levels, frozen):
        block = level["slots pooled"][stat]
        per_slot = "  ".join(f"{value:7.3f}" for value in block["per slot"])
        print(
            f"    {tag:>19}{per_slot:>36}{block['spread']:10.4f}{_relative(block):9.3f}"
            f"{block['slot share of variance']:10.4f}{block['role agreement']:12.4f}"
            f"{block['role pairs']:8.0f}{block['cells']:8.0f}"
        )


def _print_seed_rows(levels: dict[str, dict], frozen: dict, stat: str) -> None:
    """Print the per-seed readings and the matched control they are read against."""
    header = "".join(
        f"{name:>26}{'>ctrl':>7}"
        for name in ("spread /seed", "slot var /seed", "role agree /seed")
    )
    print(f"    {'arm':>19}{header}{'role pairs /seed':>26}")
    for tag, level, draws in _slot_rows(levels, frozen):
        cells = ""
        for column in SLOT_READINGS:
            reading = slot_verdict(level, draws, stat, column)
            trio = "  ".join(f"{value:8.4f}" for value in reading["per seed"])
            cells += f"{trio:>26}{reading['verdict']:>7}"
        pairs = "  ".join(f"{seed[stat]['role pairs']:8.0f}" for seed in level["slots"])
        print(f"    {tag:>19}{cells}{pairs:>26}")
    matched = next((draws for _, _, draws in _slot_rows(levels, frozen) if draws), None)
    if matched is None:
        print(f"    {'matched control':>19}  absent: no live arm on this machine")
        return
    cells = ""
    for column in SLOT_READINGS:
        values = [draw[stat][column] for draw in matched]
        span = f"{_lowest(values):.4f}-{_highest(values):.4f}"
        cells += f"{span:>26}{_highest(values):7.4f}"
    pairs = [draw[stat]["role pairs"] for draw in matched]
    span = f"{min(pairs):.0f}-{max(pairs):.0f}"
    print(f"    {'matched control':>19}{cells}{span:>26}")


def _print_spawn_note(levels: dict[str, dict], frozen: dict, stat: str) -> None:
    """Use the spawn floor quantitatively rather than printing it and moving on.

    The step-0 spread is the size of the artefact the realized draw of twelve layouts
    contributes to a *spatial* column, and :func:`spawn_floor` printed it without ever
    comparing it with anything. A between-slot spread smaller than it is smaller than
    the geometry the arm inherited before it acted.
    """
    if stat not in POSITIONAL:
        reason = (
            "every agent is at rest at step 0"
            if stat == "slot speed m/s"
            else "the step-0 trigger is a real first action, not a spawn position"
        )
        print(f"    no position control on this column and none is claimed: {reason}")
        return
    floor = frozen["arms"][COMPARISONS[0][2]]["slots control"][stat]["spawn spread"]
    spreads = {
        tag: level["slots pooled"][stat]["spread"]
        for tag, level, _ in _slot_rows(levels, frozen)
    }
    clear = [tag for tag, value in spreads.items() if value > floor]
    print(
        f"    spawn floor {floor:7.4f} in the same units, identical in every arm and "
        f"every draw: the behavioural spreads run "
        f"{min(spreads.values()):.4f}-{max(spreads.values()):.4f} and "
        f"{len(clear)} of {len(spreads)} clear it"
        + (f" ({', '.join(clear)})" if clear else "")
    )


def _print_differentiation_verdict(levels: dict[str, dict], frozen: dict) -> None:
    """Print every column two or three seeds clear, and say who else clears it.

    The re-derivation the M8.6 remediation asks for, computed rather than asserted: the
    pooled table could not say which arms differentiate, because the pooled figure is
    not the arms' reading. Two of three is the weakest thing worth printing at 3 seeds,
    it is a direction rather than a magnitude.

    Grouped by column rather than by arm, because the question the ledger got backwards
    is not "does an identity arm clear this" but "**does its frozen partner clear it
    too**". A column both clear is the arena or the reward rule; one only the identity
    arms clear is the only kind of column identity could have produced.
    """
    print("  where at least 2 of 3 seeds clear the matched control's largest draw:")
    found = False
    for stat in SLOT_STATS:
        for column in SLOT_READINGS:
            hits = []
            ceiling = float("nan")
            for tag, level, draws in _slot_rows(levels, frozen):
                if not draws:
                    continue
                reading = slot_verdict(level, draws, stat, column)
                ceiling = reading["control max"]
                if reading["above"] >= 2:
                    hits.append((tag, reading))
            if not hits:
                continue
            found = True
            baselines = [tag for tag, _ in hits if tag.startswith("frozen")]
            print(
                f"    {stat} / {column}: control max {ceiling:.4f}, "
                + (
                    f"and {', '.join(baselines)} "
                    f"{'clears' if len(baselines) == 1 else 'clear'} it too -- not "
                    "identity"
                    if baselines
                    else "and NO frozen baseline clears it -- identity arms only"
                )
            )
            for tag, reading in hits:
                per_seed = "  ".join(f"{value:8.4f}" for value in reading["per seed"])
                print(f"      {tag:>19}  {reading['verdict']}  {per_seed}")
    if not found:
        print("    none, on any statistic or any arm")


def joint_kills(levels: dict[str, dict], frozen: dict) -> None:
    """Print the joint-kill share per arm, with its victim count and its chance floor.

    Clause one of the discriminator, and the column nine previous mechanisms have failed
    on. It is a share of **damage** events, so it cannot see herding at all -- which is
    why the encirclement table exists -- but it is the column every earlier arm is on
    the
    record in, so a rise here is directly comparable with nine failures.

    ``DEGENERATE`` below :data:`MIN_VICTIMS` pooled victims is Milestone 5's gate, not a
    third verdict to argue around: the share is then a ratio of small integers and one
    more co-attacked kill moves it by 1/victims. Raw and within-cycle sit side by side
    because the raw figure counts contributors whose damage the victim healed away and
    ran
    3.0x the honest number when last checked.

    **Three of the five JOINT columns are one reading.** ``share of victims 2+`` is
    ``multi-killer victims / victims`` by definition, and ``killers/kill (cyc)`` is
    exactly ``1 + share of victims 2+`` on any arm where no victim ever had a *third*
    contributor inside one strike cycle -- the mean of a variable taking only the values
    1 and 2 is one plus the share at 2. That has held on all four arms and on every arm
    this project has measured, so the derived column is not printed beside the counts it
    is derived from; it is stated as arithmetic. Whether it holds is a property of the
    data rather than an invariant, so it is measured per arm by
    :func:`pack_columns_are_one_reading` and the column comes back if it ever fails.
    """
    print()
    print(
        "=== clause 1: the joint-kill share, the column nine mechanisms failed on ==="
    )
    merged = pack_columns_are_one_reading(levels, frozen)
    print(
        "  share of victims 2+ = 2+ killers / victims, and killers/kill (cyc) is 1 +"
        " that,"
        + (
            " exactly, on all four arms: no victim had a third contributor inside one "
            "strike cycle. So it is stated here rather than printed as a fourth column."
            if merged
            else " EXCEPT on some arm here, where a victim had a third contributor "
            "inside one strike cycle -- so both columns are printed."
        )
    )
    extra = "" if merged else f"{'share 2+':>10}{'ctrl':>7}"
    print(
        f"{'arm':>19}{'killers/kill cyc':>18}{'per seed':>26}{'ctrl':>7}{'victims':>9}"
        f"{'2+ killers':>11}{extra}{'1 kill moves':>13}{'raw':>7}{'verdict':>12}"
    )
    for label, live, reference in COMPARISONS:
        for tag, level in (
            (f"frozen {reference}", frozen["arms"][reference]),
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
            cells = (
                ""
                if merged
                else f"{pooled['share of victims 2+']:10.3f}"
                f"{control['share of victims 2+']:7.3f}"
            )
            print(
                f"{tag:>19}{pooled['killers/kill (cyc)']:18.4f}{per_seed:>26}"
                f"{control['killers/kill (cyc)']:7.3f}{victims:9.0f}"
                f"{pooled['multi-killer victims']:11.0f}{cells}"
                f"{1.0 / max(victims, 1.0):13.4f}{pooled['killers/kill (raw)']:7.3f}"
                f"{verdict:>12}"
            )
        print(f"    ^ {label}")


def pack_columns_are_one_reading(levels: dict[str, dict], frozen: dict) -> bool:
    """Return whether ``killers/kill (cyc)`` is exactly ``1 + share of victims 2+``.

    True on every arm this project has measured, which means printing both as separate
    rows shows one shift twice and reads as two pieces of agreeing evidence rather than
    one. It is arithmetic rather than an invariant -- a victim with three
    contributors inside one strike cycle breaks it -- so it is measured here and the
    tables that used to print both columns ask this before dropping one.
    """
    sources = list(levels.values()) + list(frozen["arms"].values())
    for level in sources:
        pooled = level["behaviour pooled"]
        contributors = pooled["killers/kill (cyc)"] * pooled["victims"]
        beyond_a_second = contributors - pooled["victims"]
        if abs(beyond_a_second - pooled["multi-killer victims"]) >= 1e-9:
            return False
    return True


def encirclement(levels: dict[str, dict], frozen: dict) -> None:
    """Print encirclement per arm against its own control and the control's own spread.

    Clause two of the discriminator, and the only coordination reading here that needs
    no
    hit: two Predators can pen a Prey between them for a hundred steps and land nothing,
    and every other column is a function of damage. The clause asks for a rise **above
    the control by more than the control's own spread**, which is why the five-draw
    spread is printed beside the gap rather than one control number -- and why the draws
    are also printed as a **range** under each comparison rather than as a mean and a
    peak-to-peak: two of the three seeds of each identity arm sit inside that range,
    and quoting the mean hides which.

    The pair-observation count is printed as a share of the baseline's for the same
    reason. Both identity arms produced fewer, because their Predators starved more, so
    the rise is measured over a smaller and later sample of a team that hunted less.
    """
    print()
    print(
        f"=== clause 2: encirclement inside {ENCIRCLE_RADIUS:.0f} m, no hit needed ==="
    )
    geometric = frozen["geometric null"]
    print(
        f"  geometric null for this arena: spread "
        f"{geometric['encircle spread deg']:.2f} deg, share >{WIDE_SPREAD_DEG:.0f} deg "
        f"{geometric['share of pairs >90 deg']:.4f} over {geometric['pairs']:.0f} "
        "uniform pair-observations. Isotropic would be exactly 90.00 and 0.5000; the "
        "walls account for the difference."
    )
    print(
        f"{'arm':>19}{'width':>7}{'spread deg':>12}{'per seed':>26}{'ctrl':>8}"
        f"{'ctrl spread':>12}{'gap':>8}{'beats spread':>14}{'>90 share':>11}{'ctrl':>7}"
        f"{'ctrl spread':>12}{'gap':>9}{'beats spread':>14}{'pairs':>8}"
    )
    for label, live, reference in COMPARISONS:
        for tag, level, width in (
            (
                f"frozen {reference}",
                frozen["arms"][reference],
                frozen["observation width"],
            ),
            (live, levels.get(live), obs.OBS_DIM),
        ):
            if level is None:
                continue
            _print_encircle_row(tag, level, width)
        print(f"    ^ {label}")
        if live in levels:
            _print_control_range(levels[live], frozen["arms"][reference])


def _print_control_range(level: dict, baseline: dict) -> None:
    """Print the control's draws as a range, and the arm's sample beside the
    baseline's."""
    for column, key, digits in (
        ("encircle spread deg", "control draws by encirclement", 2),
        ("share of pairs >90 deg", "control draws by wide share", 4),
    ):
        draws = level[key]
        seeds = [reading[column] for reading in level["behaviour"]]
        inside = sum(1 for value in seeds if min(draws) <= value <= max(draws))
        print(
            f"      {column:22s} control draws {min(draws):.{digits}f} to "
            f"{max(draws):.{digits}f} over {len(draws)} draws; {inside} of "
            f"{len(seeds)} arm seeds inside that range"
        )
    here = level["behaviour pooled"]["encircle pairs"]
    there = baseline["behaviour pooled"]["encircle pairs"]
    print(
        f"      pair-observations {here:.0f} against the baseline's {there:.0f}, "
        f"{abs(here - there) / there:.1%} {'fewer' if here < there else 'more'}"
    )


def _print_encircle_row(tag: str, level: dict, width: float) -> None:
    """Print one arm's encirclement row, each half against the control's spread."""
    pooled = level["behaviour pooled"]
    control = level["behaviour control"]
    per_seed = "  ".join(
        f"{reading['encircle spread deg']:7.2f}" for reading in level["behaviour"]
    )
    cells = []
    for column, draws_key in (
        ("encircle spread deg", "control draws by encirclement"),
        ("share of pairs >90 deg", "control draws by wide share"),
    ):
        draws = level.get(draws_key, [])
        spread = float(np.ptp(draws)) if draws else float("nan")
        gap = pooled[column] - control[column]
        cells.append(
            (control[column], spread, gap, "n/a" if not draws else str(gap > spread))
        )
    print(
        f"{tag:>19}{width:7.0f}{pooled['encircle spread deg']:12.2f}{per_seed:>26}"
        f"{cells[0][0]:8.2f}{cells[0][1]:12.2f}{cells[0][2]:+8.2f}{cells[0][3]:>14}"
        f"{pooled['share of pairs >90 deg']:11.4f}{cells[1][0]:7.3f}{cells[1][1]:12.4f}"
        f"{cells[1][2]:+9.4f}{cells[1][3]:>14}{pooled['encircle pairs']:8.0f}"
    )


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
    print(f"{'arm':>19}{header}{'pred survivors':>16}{'prey eaten/ep':>15}")
    for _, live, reference in COMPARISONS:
        for tag, level in (
            (f"frozen {reference}", frozen["arms"][reference]),
            (live, levels.get(live)),
        ):
            if level is None:
                continue
            pooled = level["behaviour pooled"]
            cells = "".join(f"{pooled[key]:20.3f}" for key in CONTEXT)
            survivors = float(
                np.mean([reading["pred survivors"] for reading in level["trained"]])
            )
            eaten = float(
                np.mean([reading["prey eaten/ep"] for reading in level["trained"]])
            )
            print(f"{tag:>19}{cells}{survivors:16.3f}{eaten:15.3f}")


def directions(levels: dict[str, dict], frozen: dict) -> None:
    """Print the paired-seed direction verdict for each one-variable comparison.

    Paired by seed: seed *i* of an identity arm and seed *i* of its Milestone 7 partner
    share a training seed, so the sign of the difference is a within-seed reading. Three
    seeds cannot carry a significance test and conclusions have been retracted here for
    over-claiming, so what is printed is direction agreement and the measured spread.

    ``share of victims 2+`` is **merged into** the ``killers/kill (cyc)`` row rather
    than printed under it. The two were byte-identical on every arm here -- one is the
    other plus one -- so two rows of the same shift read as two agreeing pieces of
    evidence for a claim that has one. :func:`pack_columns_are_one_reading` decides,
    per arm, and the row splits again the moment the arithmetic stops holding.
    """
    print()
    print("=== direction, paired by seed, one variable per comparison, no p-values ===")
    print("  Each pair moves ONE thing: whether a Predator knows which Predator it is.")
    merged = pack_columns_are_one_reading(levels, frozen)
    print(
        "  killers/kill (cyc) below is ALSO the share of victims 2+ shifted by 1: "
        + (
            "the two rows were identical, so they are one row now."
            if merged
            else "not on every arm here, so both rows are printed."
        )
    )
    columns = ("killers/kill (cyc)",)
    if not merged:
        columns += ("share of victims 2+",)
    columns += ("encircle spread deg", "share of pairs >90 deg", "kills/200 steps")
    for key in columns:
        print(f"  {key}")
        for label, live, reference in COMPARISONS:
            if live not in levels:
                continue
            left = [reading[key] for reading in frozen["arms"][reference]["behaviour"]]
            right = [reading[key] for reading in levels[live]["behaviour"]]
            print(f"    {label:>29}  {direction(left, right)}")


def discriminator(levels: dict[str, dict], frozen: dict) -> None:
    """State the verdict fixed before the run, clause by clause.

    Written down before either arm was trained, so the reading cannot be chosen after
    seeing it.
    Coordination is SUPPORTED if, with identity visible, ``killers per kill (within one
    strike cycle)`` rises above the arm's own control with the direction agreeing across
    all three seeds, **or** encirclement rises above its own control by more than the
    control's spread. NOT supported if both stay at their controls.
    """
    print()
    print("=== the discriminator, as written before the run ===")
    for label, live, reference in COMPARISONS:
        if live not in levels:
            continue
        level = levels[live]
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        joint_gap = pooled["killers/kill (cyc)"] - control["killers/kill (cyc)"]
        per_seed = [reading["killers/kill (cyc)"] for reading in level["behaviour"]]
        agree = all(value > control["killers/kill (cyc)"] for value in per_seed)
        draws = level.get("control draws by encirclement", [])
        spread = float(np.ptp(draws)) if draws else float("nan")
        encircle_gap = pooled["encircle spread deg"] - control["encircle spread deg"]
        clause_one = joint_gap > 0.0 and agree
        clause_two = encircle_gap > spread
        print(
            f"  {label} ({live}), {pooled['victims']:.0f} pooled victims:\n"
            f"    clause 1  killers/kill (cyc) {pooled['killers/kill (cyc)']:.4f} "
            f"against control {control['killers/kill (cyc)']:.4f}, gap "
            f"{joint_gap:+.4f}, all three seeds above control: {agree}  -> "
            f"{'FIRES' if clause_one else 'does not fire'}\n"
            f"    clause 2  encirclement {pooled['encircle spread deg']:.2f} against "
            f"control {control['encircle spread deg']:.2f}, gap {encircle_gap:+.2f} "
            f"against a control spread of {spread:.2f}  -> "
            f"{'FIRES' if clause_two else 'does not fire'}"
        )
        if pooled["victims"] < MIN_VICTIMS:
            print(
                f"    DEGENERATE: {pooled['victims']:.0f} pooled victims is under "
                f"{MIN_VICTIMS}, so the share has no denominator worth reading"
            )
        print(
            "    verdict: "
            + (
                "SUPPORTED"
                if clause_one or clause_two
                else "NOT supported -- both columns sit at their control"
            )
        )
    del frozen


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--premise",
        action="store_true",
        help="Measure the arena readings only; no arm has to be trained.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the whole Milestone 8 report, M8.2 before any coordination column."""
    arguments = build_arg_parser().parse_args(argv)
    reading = premise()
    print_premise(reading)
    if arguments.premise:
        return 0

    from scripts.m8_frozen_m7 import FROZEN

    check_frozen(FROZEN)
    print()
    levels: dict[str, dict] = {}
    for values in IDENTITY.levels:
        tag = IDENTITY.tag(values)
        # Every seed, not just the first: an arm still training has seed0 on disk and
        # nothing else, and a report that read it would quietly compare one seed against
        # three. ``read_level`` would fail on the missing file, which is better than a
        # column, but the message names a path rather than the situation.
        written = [
            seed
            for seed in SEEDS
            if Path(IDENTITY.run_dir(values), f"seed{seed}", "summary.json").is_file()
        ]
        if len(written) < len(list(SEEDS)):
            print(
                f"  {tag}: {len(written)} of {len(list(SEEDS))} seeds on this machine, "
                "skipped rather than reported on a partial arm"
            )
            continue
        levels[tag] = read_identity_arm(tag, values)
    if not levels:
        print(
            "no identity arm is trained; run scripts/m3d_cost_sweep "
            "--parameter identity"
        )
        return 1
    provenance(levels, FROZEN)
    control_cross_check(levels, FROZEN)
    control_reproduces(FROZEN)
    spawn_floor(levels, FROZEN)
    ablation(levels, FROZEN)
    differentiation(levels, FROZEN)
    joint_kills(levels, FROZEN)
    encirclement(levels, FROZEN)
    context(levels, FROZEN)
    directions(levels, FROZEN)
    discriminator(levels, FROZEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
