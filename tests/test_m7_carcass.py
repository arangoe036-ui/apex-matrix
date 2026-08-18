"""Milestone 7: a pack kill feeds the whole pack, and what that changes.

Eight mechanisms failed to produce packing -- a proximity reward, damage sharing,
visible wounds, a priced swing, more time, a chase asymmetry, concealment and a
teammate's visible motion -- and Milestone 6 closed the last loophole in the
diagnosis by showing the motion channels were genuinely *used*.
What is left is arithmetic. A kill takes two strikes at a ``STRIKE_COOLDOWN_STEPS`` = 10
step cooldown, so two Predators on one Prey kill about twice as fast as one alone; a
capture split by damage dealt pays each of them half of it. **Half of twice as fast is
exactly neutral**, so no gradient toward packing has ever existed.

:class:`~src.envs.core_env.CarcassConfig` is the fix and it is an accounting change
rather than a new mechanic: four wolves on an elk do not each get a quarter of a meal.
Two fields, independent on purpose, because reward and food are separate questions:

* ``undivided_capture_credit`` -- every contributor takes the **full**
  ``CAPTURE_REWARD``. A non-contributor still takes nothing.
* ``carcass_share`` -- how much of ``capture_energy`` a contributor is fed beyond its
  damage share, because a carcass has finite mass.

Both default to the pre-Milestone-7 arena, so every figure this project has published
still describes the arena it was measured in and every checkpoint in ``runs/`` still
replays as itself. The tests below are in three groups: what the rule pays, what the
carcass feeds, and what the config plumbing must refuse.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.m3d_cost_sweep import (
    BASE_CONFIG,
    HARE_PREDATOR_SPEED,
    HARE_PREY_SPEED,
    PARAMETERS,
    write_override,
)
from src.algorithms.mappo import TrainerConfig
from src.envs.core_env import (
    ApexMatrixEnv,
    CarcassConfig,
    MetabolismConfig,
    TraitConfig,
)
from src.envs.observation import (
    IdentityConfig,
    MAX_ENERGY,
    MAX_HEALTH,
    PREY,
    STRIKE_COOLDOWN_STEPS,
)
from src.envs.rewards import CAPTURE_REWARD, PREDATOR_ENERGY_DECAY
from src.visualization.run_loader import RunConfigError, resolve_carcass_config
from tests import fixtures

SEED = 7
# The rollout seed for ``test_captures_stay_one_per_dead_prey_over_a_whole_undivided
# _rollout``, chosen because a uniform-random team at 40 m produces a kill with two
# contributors on it there -- 6 predations and 1 shared -- which is the only case in
# which that test can tell the credit rules apart. Two of the first eight seeds do.
ROLLOUT_SEED = 6
REST_ACTION = np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)
TRIGGER_ACTION = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
# The treatment, at the level ``runs/m7_carcass`` trains at: every contributor is paid
# a whole capture and fed a whole carcass.
CARCASS = CarcassConfig(undivided_capture_credit=True, carcass_share=1.0)
# ``runs/m7_carcass_lean``: the same reward rule, and the energy of the old one.
LEAN = CarcassConfig(undivided_capture_credit=True, carcass_share=0.0)
# ``runs/m6_intent_fast``'s traits, and the reason that arm appears in a Milestone 7
# test: the default IS the shared ceiling, so an arm at 12.0/12.0 cannot tell
# ``traits=resolve_traits_config(run)`` from ``traits=None`` and cannot falsify the
# claim that the probe replays each arm in its own arena.
HARE = TraitConfig(
    predator_max_speed=HARE_PREDATOR_SPEED, prey_max_speed=HARE_PREY_SPEED
)


def _wolves(
    count: int,
    carcass: CarcassConfig | None = None,
    metabolism: MetabolismConfig | None = None,
) -> ApexMatrixEnv:
    """Return a ``count``-Predator, 1-Prey arena with everyone in strike geometry.

    The same geometry as ``test_environment._three_wolves``: every Predator faces the
    one Prey from inside its own strike arc, so which of them lands a hit is decided by
    the action it is handed and never by where it is standing. Energy starts at 10.0,
    far enough below ``MAX_ENERGY`` that a whole carcass can be banked without the
    ``min`` clamp hiding what was credited.
    """
    environment = ApexMatrixEnv(
        num_predators=count,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=64,
        metabolism=metabolism,
        carcass=carcass,
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (100.0, 100.0)
    prey.velocity[:] = 0.0
    for index, offset in enumerate((-3.0, 3.0, 0.0)[:count]):
        predator = world.agents[f"predator_{index}"]
        predator.velocity[:] = 0.0
        if offset == 0.0:
            predator.position[:] = (100.0, 97.0)
            predator.orientation = float(np.pi / 2.0)
        else:
            predator.position[:] = (100.0 + offset, 100.0)
            predator.orientation = 0.0 if offset < 0 else float(np.pi)
        predator.energy = 10.0
    world.steps_since_struck[:] = 0
    return environment


def _rest_drain(metabolism: MetabolismConfig) -> float:
    """Return the energy a stationary agent burns over one decision step."""
    from src.envs.core_env import DT, FRAME_SKIP

    return (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT


# --- What the rule pays -------------------------------------------------------


def test_two_equal_contributors_each_take_a_whole_capture_not_half() -> None:
    """**The load-bearing test of Milestone 7**, and the one the design turns on.

    Two Predators empty one Prey in the same decision step. Under the committed default
    each is paid ``CAPTURE_REWARD / 2`` -- that is
    ``test_two_predators_striking_one_prey_split_the_capture_evenly``, still green and
    still the shipped arena. Under ``undivided_capture_credit`` each is paid the
    **whole** ``CAPTURE_REWARD``, so the pair takes 2.0 captures out of one carcass.

    That is the whole arithmetic of the milestone in one assertion. Two Predators on one
    Prey kill it in one decision step where a lone Predator needs ten per swing, so
    undivided credit makes the pack's rate advantage a reward advantage rather than
    cancelling it. Every quantity below is absolute, so the mutations that matter fail
    it: divide by the contributor count and each reads 0.5; pay from ``events.captures``
    and predator_0 reads 1.0 while predator_1 reads 0.0.

    ``captures`` is unchanged and that is asserted here rather than elsewhere, because
    it is the property the kills column, the strike detector and the
    ``captures == captured`` cross-check all rest on: **one** per dead Prey, to the
    largest contributor, whatever the payout does.
    """
    environment = _wolves(2, carcass=CARCASS)
    world = environment.world
    damage = environment.metabolism.strike_damage
    assert 2.0 * damage >= world.health[world.agent_index["prey_0"]]

    _, rewards, terminations, _, infos = environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": TRIGGER_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert terminations["prey_0"] is True
    for agent_id in ("predator_0", "predator_1"):
        assert infos[agent_id]["damage_dealt"] > 0.0, agent_id
        assert infos[agent_id]["capture_credit"] == pytest.approx(1.0), agent_id
        assert rewards[agent_id] == pytest.approx(
            CAPTURE_REWARD + PREDATOR_ENERGY_DECAY, abs=1e-4
        ), agent_id
    paid = sum(infos[agent_id]["capture_credit"] for agent_id in infos)
    assert paid == pytest.approx(2.0, abs=1e-6)
    # One dead Prey, one capture, credited once. The count is not the payout.
    assert sum(infos[agent_id]["captures"] for agent_id in infos) == 1
    assert sum(1 for info in infos.values() if info["captured"]) == 1


def test_undivided_credit_pays_a_non_contributor_nothing_at_all() -> None:
    """Scavenging is not a strategy at either setting, which is what makes it a rule.

    Three Predators in one wedge and only two of them swing. predator_2 stands exactly
    where the retired ``PACK_PROXIMITY_COEF`` would have paid it, inside strike range of
    a Prey that dies this step, and it collects nothing: no credit, no reward beyond the
    per-step energy tick, no energy, no capture. Undivided credit multiplies what a
    *contributor* is paid and must not widen who counts as one -- pay every living
    Predator instead of every damage-holder and this is the test that fails.
    """
    environment = _wolves(3, carcass=CARCASS)
    world = environment.world
    metabolism = environment.metabolism
    drain = _rest_drain(metabolism)

    _, rewards, _, _, infos = environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": TRIGGER_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert world.agents["prey_0"].alive is False
    for agent_id in ("predator_0", "predator_1"):
        assert infos[agent_id]["capture_credit"] == pytest.approx(1.0), agent_id
    assert infos["predator_2"]["damage_dealt"] == 0.0
    assert infos["predator_2"]["capture_credit"] == 0.0
    assert infos["predator_2"]["captures"] == 0
    assert rewards["predator_2"] == pytest.approx(PREDATOR_ENERGY_DECAY)
    assert world.agents["predator_2"].energy == pytest.approx(10.0 - drain, abs=1e-4)


def test_unequal_contributors_each_take_a_whole_capture_when_credit_is_undivided() -> (
    None
):
    """A 2/3 - 1/3 damage split pays 1.0 and 1.0, and the *energy* still splits.

    The half of the rule that cannot pass by construction. predator_0 lands a full
    strike, predator_1 finishes into the remaining 25 health a step later, so the
    damage shares are exactly 2/3 and 1/3 -- the arithmetic
    ``test_the_capture_split_follows_damage_dealt_over_the_preys_lifetime`` pins at the
    default. Undivided credit pays both of them a whole capture anyway, which is the
    point: **who** contributed is still decided by damage that still stands, and only
    the division changed.

    At ``carcass_share`` 0.0 the energy is still 2/3 and 1/3 of one carcass, so this is
    also the test that the two fields are independent: a build that keyed energy off the
    credit rule feeds both Predators a whole carcass here and fails.
    """
    environment = _wolves(3, carcass=LEAN)
    world = environment.world
    metabolism = environment.metabolism
    damage = metabolism.strike_damage
    prey = world.agents["prey_0"]
    prey.health = 1.5 * damage
    world.steps_since_struck[:] = 0
    drain = _rest_drain(metabolism)

    environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": REST_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert prey.alive is True
    _, rewards, _, _, infos = environment.step(
        {
            "predator_0": REST_ACTION,
            "predator_1": TRIGGER_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert prey.alive is False
    for agent_id in ("predator_0", "predator_1"):
        assert infos[agent_id]["capture_credit"] == pytest.approx(1.0), agent_id
        assert rewards[agent_id] == pytest.approx(
            CAPTURE_REWARD + PREDATOR_ENERGY_DECAY, abs=1e-4
        ), agent_id
    assert infos["predator_2"]["capture_credit"] == 0.0
    for agent_id, share in (("predator_0", 2.0 / 3.0), ("predator_1", 1.0 / 3.0)):
        assert world.agents[agent_id].energy == pytest.approx(
            10.0 - 2.0 * drain + metabolism.capture_energy * share, abs=1e-3
        ), agent_id


def test_captures_stay_one_per_dead_prey_over_a_whole_undivided_rollout() -> None:
    """The integer metric is untouched by the payout rule, measured over a rollout.

    ``captures`` is what the kills column, the strike detector and the
    ``captures == captured`` cross-check all rest on, so it is checked the same way
    ``test_captures_equal_predation_deaths_and_starvation_is_counted_apart`` checks it
    at the default: a random-action rollout in a shrunken arena, where a uniform policy
    lines Prey up inside the strike cone often enough to produce kills.

    Two quantities are asserted and they are different quantities. ``captures`` summed
    over the team must equal the number of Prey that died of predation, exactly. Total
    ``capture_credit`` must equal the number of **contributor-victim pairs**, which is
    what undivided credit means. Credit the count instead of the contributors and the
    second equality fails; divide the credit and it fails the other way.

    **The rollout must contain a shared kill or it asserts nothing**, because on solo
    kills the two quantities are equal at every setting of the rule and the whole test
    would pass with the milestone deleted. A uniform-random policy hardly ever produces
    one: over the first eight seeds of this arena it manages a joint kill on two of
    them, so the seed is fixed at one that does and the joint kill is asserted rather
    than hoped for. That is also what makes ``credit > captures`` a real inequality
    here -- one Prey died with two Predators holding damage on it, and it paid two
    captures.
    """
    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=0,
        num_food=4,
        max_cycles=200,
        arena_size=40.0,
        carcass=CARCASS,
    )
    # Fixed at a seed whose random rollout contains a shared kill; see the docstring.
    rng = np.random.default_rng(ROLLOUT_SEED)
    environment.reset(seed=ROLLOUT_SEED)
    world = environment.world
    captures = 0
    predations = 0
    credit = 0.0
    contributor_pairs = 0
    shared_kills = 0
    while environment.agents:
        actions = {
            agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            for agent_id in environment.agents
        }
        before = world.team_rows(PREY).copy()
        _, _, _, _, infos = environment.step(actions)
        captures += sum(int(info["captures"]) for info in infos.values())
        predations += sum(1 for info in infos.values() if info["captured"])
        credit += sum(float(info["capture_credit"]) for info in infos.values())
        for row in before:
            if infos.get(world.agent_ids[row], {}).get("captured"):
                contributors = int(np.count_nonzero(world.damage_dealt[:, row] > 0.0))
                contributor_pairs += contributors
                shared_kills += int(contributors > 1)
    assert predations > 0, "no prey died of predation, so this asserts nothing"
    assert shared_kills > 0, (
        "every kill in this rollout was solo, so contributor-victim pairs and captures "
        "are the same number and the credit rule is not under test at all"
    )
    assert captures == predations
    assert credit == pytest.approx(float(contributor_pairs), abs=1e-6)
    assert credit > float(captures)


def _rollout_counts(carcass: CarcassConfig, seed: int) -> dict[str, float]:
    """Return the probe's pooled counters over one uniform-random rollout.

    The same 40 m arena the credit-rule rollout test uses, for the same reason: a
    uniform-random team in the default 80 m arena hardly ever puts two Predators on one
    Prey, and a rollout with no shared kill cannot tell any of these counters apart.
    """
    from scripts.tuning_report import probe_counts
    from scripts.viewer_behaviour_probe import Probe, run_episode

    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=0,
        num_food=4,
        max_cycles=200,
        arena_size=40.0,
        carcass=carcass,
    )
    probe = Probe(4, 8)
    run_episode(environment, probe, None, seed, np.random.default_rng(seed))
    environment.close()
    return probe_counts(probe)


def test_the_probe_counts_the_pairs_the_arena_paid_and_not_the_ones_it_could_not() -> (
    None
):
    """The payout counterfactual is the LIVING contributor count, and it is measured.

    ``scripts.m7_carcass_report.payout`` used to divide by ``killers/kill (raw)`` and
    call the result exact. It is not: raw counts every row holding standing damage
    against the victim, and ``_apply_damage`` zeroes the rows of contributors that
    starved before it died, renormalizing the share over whoever is left. On the
    reference arm that is 90 raw pairs against 89 living, so "exactly
    ``killers/kill (raw)``" printed 1.1688x where the split rule would really have paid
    1.1558x -- a wrong figure on the arm every Milestone 7 column is compared against.

    So the probe now carries both, and the pair the report quotes is asserted against
    the credit the **arena** paid rather than against a reconstruction of it: one per
    dead Prey under the split rule, one per paid contributor under undivided credit. The
    same rollout is played under both rules, and it contains a shared kill under each --
    without one, ``paid pairs`` and ``victims`` are the same number and neither equality
    can fail. The tolerance is absolute and loose: ``damage_dealt`` is float32, so a
    split-rule share sums to 1.0 to about 5e-9 per victim, while a rule mismatch is a
    whole capture out.

    The minor payee's share is pinned too, because
    :func:`~scripts.m7_carcass_report.credit_floor` claims in prose that the missing
    floor under undivided credit is unreachable at the committed dials. It holds exactly
    ``(MAX_HEALTH - strike_damage) / MAX_HEALTH`` here: two landed strikes kill, the
    second is capped at what the Prey had left, and 0.35 is as small as a contributor's
    share can get.
    """
    for carcass in (CarcassConfig(), CARCASS):
        counts = _rollout_counts(carcass, ROLLOUT_SEED)
        assert counts["victims"] > 0.0, carcass
        assert counts["shared_paid_victims"] > 0.0, (
            "every kill in this rollout was solo, so the paid pair count and the "
            "victim count are the same number and neither equality below can fail"
        )
        assert counts["paid_killers"] > counts["victims"], carcass
        assert counts["paid_killers"] <= counts["killers_raw"], (
            "more pairs were paid than hold standing damage, which is impossible: the "
            "paid set is the living subset of the standing one"
        )
        expected = (
            counts["paid_killers"]
            if carcass.undivided_capture_credit
            else counts["victims"]
        )
        assert counts["credit_paid"] == pytest.approx(expected, abs=1e-4), carcass
        assert counts["minor_paid_n"] == counts["shared_paid_victims"], (
            "this rollout's shared kills have two contributors each, so there is one "
            "minor payee per shared kill"
        )
        share = counts["minor_paid_share_sum"] / counts["minor_paid_n"]
        floor = (MAX_HEALTH - MetabolismConfig().strike_damage) / MAX_HEALTH
        assert share == pytest.approx(floor, abs=1e-6), carcass


def test_a_payee_whose_last_hit_was_a_cycle_earlier_is_counted_as_stale() -> None:
    """The distribution :func:`credit_floor` reports, pinned in both directions.

    Undivided credit has no floor -- ``contributed = damage_share > 0.0`` -- which the
    design calls for and which is only honest while something reports what the rule is
    paying over. The reported figure that carries the argument is **staleness**: on
    ``carcass_lean`` 14 of 18 shared kills paid a whole capture to a contributor whose
    last hit landed outside one ``STRIKE_COOLDOWN_STEPS`` cycle of the kill, and in 10
    of those the stale payee was the *larger* contributor. Both halves of that sentence
    come from these counters, so both are pinned on rollouts that contain the case:

    * seed 17 pays a stale **minor** payee -- the early wounder holds the larger share
      and the finisher the smaller, and ``killers_in_cycle`` sees one contributor where
      ``killers_raw`` sees two.
    * seed 19 pays a stale payee that is **not** the minor one, which is why the two
      counters are kept apart rather than one being read as the other.
    * seed 6 has a shared kill with nothing stale, so a predicate inverted or a counter
      wired to a constant fails on one of the three.
    """
    for seed, stale, minor_stale in (
        (17, 1.0, 1.0),
        (19, 1.0, 0.0),
        (ROLLOUT_SEED, 0.0, 0.0),
    ):
        counts = _rollout_counts(CarcassConfig(), seed)
        assert counts["shared_paid_victims"] == 1.0, seed
        assert counts["shared_paid_stale"] == stale, seed
        assert counts["minor_paid_stale"] == minor_stale, seed
        # The within-cycle column has to see the same staleness, or one of the two is
        # measuring something else: a stale contributor is exactly one the cycle column
        # does not count.
        assert counts["killers_in_cycle"] == counts["killers_raw"] - stale, seed


# --- What the carcass feeds ---------------------------------------------------


def test_a_whole_carcass_feeds_every_contributor_and_a_lean_one_splits() -> None:
    """``carcass_share`` moves the energy and nothing else, at three levels.

    The same two-Predator kill measured at ``carcass_share`` 0.0, 0.5 and 1.0 with the
    credit rule held on. Each contributor banks
    ``capture_energy * (damage_share + share * (1 - damage_share))``, so at an even
    two-way split that is half, three quarters and a whole carcass -- and the reward is
    identical at all three, which is what "energy is modelled separately" means.

    0.0 is the level that matters most, because it is the claim that the committed
    default's arithmetic survives the new field: it must be the damage-weighted split
    **exactly**, not approximately.
    """
    paid: dict[float, float] = {}
    for share, expected in ((0.0, 0.5), (0.5, 0.75), (1.0, 1.0)):
        environment = _wolves(
            2, carcass=CarcassConfig(undivided_capture_credit=True, carcass_share=share)
        )
        world = environment.world
        metabolism = environment.metabolism
        _, rewards, _, _, infos = environment.step(
            {
                "predator_0": TRIGGER_ACTION,
                "predator_1": TRIGGER_ACTION,
                "prey_0": REST_ACTION,
            }
        )
        drain = _rest_drain(metabolism)
        for agent_id in ("predator_0", "predator_1"):
            banked = expected * metabolism.capture_energy
            assert 10.0 - drain + banked < MAX_ENERGY, "the clamp would hide this"
            assert world.agents[agent_id].energy == pytest.approx(
                10.0 - drain + banked, abs=1e-4
            ), f"{agent_id} at carcass_share {share}"
            assert infos[agent_id]["capture_credit"] == pytest.approx(1.0)
        paid[share] = rewards["predator_0"]
    assert paid[0.0] == pytest.approx(paid[1.0])
    assert paid[0.5] == pytest.approx(paid[1.0])


def test_a_lone_killer_banks_one_whole_carcass_at_every_share() -> None:
    """The field cannot move solo hunting, and that is why it is safe to move.

    93-98% of kills in this arena are one Predator alone, and a Predator's break-even is
    1.29 kills against a per-capita Prey supply of 2 -- so a field that scaled *every*
    kill's energy would move Predator viability and ``m7_carcass_lean`` would measure
    starvation rather than carcass sharing. A lone killer holds the whole damage share,
    ``x + share * (1 - x)`` is exactly 1.0 at ``x`` = 1.0, and this is the assertion
    that the arithmetic works out that way at both ends of the range.
    """
    for carcass in (CarcassConfig(), LEAN, CARCASS, CarcassConfig(carcass_share=0.4)):
        environment = _wolves(1, carcass=carcass)
        world = environment.world
        metabolism = environment.metabolism
        world.health[world.agent_index["prey_0"]] = 0.5 * metabolism.strike_damage
        _, _, _, _, infos = environment.step(
            {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION}
        )
        assert world.agents["prey_0"].alive is False
        assert infos["predator_0"]["capture_credit"] == pytest.approx(1.0)
        assert world.agents["predator_0"].energy == pytest.approx(
            10.0 - _rest_drain(metabolism) + metabolism.capture_energy, abs=1e-4
        ), carcass


# --- What the plumbing must refuse --------------------------------------------


def test_the_absent_carcass_block_is_the_pre_milestone_7_arena() -> None:
    """Both fields default to the retired rule, which licenses defaulting an absence.

    ``resolve_carcass_config`` returns the defaults for a run that records no
    ``carcass`` section, and that is only sound while the defaults describe exactly one
    arena: the damage-weighted split with no carcass energy beyond it, which is what
    every run in ``runs/`` was trained under because it was the only rule there was. A
    field added later with a default that is not "the old arena" breaks the reasoning
    and breaks this test with it.

    ``runs/m6_intent`` is the case this exists for. It is the arm the Milestone 7
    comparison is against and it must resolve to the split rule, otherwise the reference
    column is not the reference arena. It **no longer loads**, as of Milestone 8.1: the
    observation went to 144 and ``_check_widths`` refuses its 136-wide weights by name,
    which ``test_every_pre_milestone_8_checkpoint_is_now_refused_by_name`` pins. This
    test still applies to it because resolving a config needs no weights, and that is
    the same fact the Milestone 8 width cross-check rests on -- so the run is still the
    right case, for a reason one milestone narrower than the one written here first.
    """
    carcass = CarcassConfig()
    assert carcass.undivided_capture_credit is False
    assert carcass.carcass_share == 0.0
    # Unconditional since both arms became committed fixtures: the on-disk guard
    # this replaced could only have skipped the assertion silently.
    for run in (fixtures.arm("m3d_cost_c000"), fixtures.arm("m6_intent")):
        assert resolve_carcass_config(run) == carcass, run


def test_a_run_recording_an_incomplete_carcass_block_refuses_to_be_replayed(
    tmp_path: Path,
) -> None:
    """A present-but-partial block is refused; an absent one is not. Both, together.

    The same asymmetry as ``traits``, for the same reason. An absent block describes one
    arena and there is nothing to resolve; a block that is present was written by a
    build that knew about carcass sharing, so a field missing from it is a disagreement
    about what the arena contains rather than a pre-Milestone-7 run -- and an M7 arm
    replayed at the wrong ``carcass_share`` is a Predator team fed on the wrong food.
    """
    import json

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "summary.json").write_text(
        json.dumps({"config": {"carcass": {"undivided_capture_credit": True}}}),
        encoding="utf-8",
    )
    with pytest.raises(RunConfigError, match="incomplete carcass block"):
        resolve_carcass_config(partial)
    with pytest.raises(RunConfigError, match="carcass_share"):
        resolve_carcass_config(partial)

    absent = tmp_path / "absent"
    absent.mkdir()
    (absent / "summary.json").write_text(
        json.dumps({"config": {"env": {"arena_size": 80.0}}}), encoding="utf-8"
    )
    assert resolve_carcass_config(absent) == CarcassConfig()

    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "carcass": {
                        "undivided_capture_credit": True,
                        "carcass_share": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert resolve_carcass_config(whole) == CARCASS


def test_a_carcass_share_outside_the_unit_interval_is_refused() -> None:
    """A degeneracy boundary at each end, and both ends are reachable from YAML.

    Below zero, contributing damage would cost a Predator energy: eating gains a
    negative branch and a wolf is punished for biting. Above one, a contributor banks
    more than the whole animal it killed, which gives energy a source larger than the
    carcass. Both bounds are legal at the boundary itself, and the shipped default sits
    on the lower one.
    """
    with pytest.raises(ValueError, match="carcass_share"):
        CarcassConfig(carcass_share=-0.01)
    with pytest.raises(ValueError, match="carcass_share"):
        CarcassConfig(carcass_share=1.01)
    assert CarcassConfig(carcass_share=0.0).carcass_share == 0.0
    assert CarcassConfig(carcass_share=1.0).carcass_share == 1.0
    assert CarcassConfig().carcass_share == 0.0


def test_the_committed_default_carries_no_carcass_block(tmp_path: Path) -> None:
    """``configs/default.yaml`` must not gain one, and the loader must still read one.

    The committed default is the arena every reported figure was measured in, and
    Milestone 7's reference level *is* that file -- so the block has to stay absent
    there and be carried by the arms' own generated configs, exactly as Milestone 5's
    ``traits`` block is. A typo in a key is refused rather than defaulted, because a
    silently ignored ``carcas_share`` is an arm that trained as the control.
    """
    import yaml

    raw = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    assert "carcass" not in raw
    assert TrainerConfig.load(BASE_CONFIG).carcass == CarcassConfig()

    path = tmp_path / "arm.yaml"
    path.write_text(
        yaml.safe_dump({"carcass": {"undivided_capture_credit": True}}), "utf-8"
    )
    assert TrainerConfig.load(path).carcass == CarcassConfig(
        undivided_capture_credit=True
    )
    path.write_text(yaml.safe_dump({"carcass": {"carcass_share": 1.0}}), "utf-8")
    assert TrainerConfig.load(path).carcass == CarcassConfig(carcass_share=1.0)

    typo = tmp_path / "typo.yaml"
    typo.write_text(yaml.safe_dump({"carcass": {"carcas_share": 1.0}}), "utf-8")
    with pytest.raises(ValueError, match="unknown CarcassConfig keys"):
        TrainerConfig.load(typo)


def test_the_carcass_arm_differs_from_the_m6_reference_in_one_block(
    tmp_path: Path,
) -> None:
    """The one-variable claim, checked from the registry instead of asserted in prose.

    ``runs/m7_carcass`` is compared with ``runs/m6_intent`` and nothing else, so the two
    configs must agree on every block but ``carcass``: same arena, same metabolism, same
    hyperparameters, same traits, same training budget. This builds both from
    :data:`PARAMETERS` the way the sweep does and diffs them field by field, so a level
    that quietly moved a second thing fails here rather than in a table three hours
    later. It reads nothing from ``runs/``, so it holds on a clean clone.
    """
    reference = PARAMETERS["intent"]
    treatment = PARAMETERS["carcass"]
    intent = TrainerConfig.load(
        write_override(
            reference.fields_moved,
            reference.levels[reference.default_index],
            tmp_path / "m6_intent.yaml",
        )
    )
    for values, expected in (
        ((True, 1.0), CARCASS),
        ((True, 0.0), LEAN),
    ):
        arm = TrainerConfig.load(
            write_override(
                treatment.fields_moved,
                values,
                tmp_path / f"m7_{treatment.tag(values)}.yaml",
            )
        )
        assert arm.carcass == expected
        assert intent.carcass == CarcassConfig()
        assert replace(arm, carcass=CarcassConfig()) == replace(
            intent, carcass=CarcassConfig()
        ), treatment.tag(values)


def test_the_carcass_rule_reaches_the_arena_and_the_run_records_it(
    tmp_path: Path,
) -> None:
    """A trainer given the block must hand it to the arena **and** write it down.

    The silent failure this exists for: an arm that trained
    with a mechanism the policy never experienced has not tested it. If
    ``MAPPOTrainer`` accepted a ``carcass`` block and built the arena without it, both
    Milestone 7 arms would train as the control, every column would agree with the
    reference, and nothing in the output would say so -- the run's own config would even
    record the treatment it never ran.

    So both halves are checked on one tiny run: the arena the trainer built holds the
    rule, and ``resolve_carcass_config`` reads it back out of the checkpoint the run
    saved. The second half is what every report depends on, because a report replays a
    policy in the arena the run recorded rather than in the one it was asked for.
    """
    from src.algorithms.mappo import MAPPOTrainer

    config = TrainerConfig.load(BASE_CONFIG)
    config.env.num_predators = 2
    config.env.num_prey = 3
    config.env.num_obstacles = 0
    config.env.num_food = 2
    config.env.max_cycles = 8
    config.training.iterations = 1
    config.training.episodes_per_iteration = 1
    config.training.baseline_episodes = 1
    config.training.eval_episodes = 1
    config.ppo.minibatches = 2
    config.ppo.epochs = 1
    config.training.experiment = "m7_wiring"
    config.training.runs_root = str(tmp_path)
    config.carcass = CARCASS

    trainer = MAPPOTrainer(config)
    assert trainer.env.carcass == CARCASS
    assert trainer.env.carcass is config.carcass
    trainer.train()
    trainer.save_checkpoint()
    assert resolve_carcass_config(trainer.run_dir) == CARCASS


def test_the_probe_replays_each_arm_in_its_own_arena_and_not_the_shipped_one() -> None:
    """``build_env`` resolves six blocks per run, and three of them were once untested.

    **The one defect in this repository whose failure mode was a fake success.** Replace
    ``carcass=resolve_carcass_config(run)`` in
    :func:`~scripts.viewer_behaviour_probe.build_env` with ``carcass=None`` and the
    whole suite still passed. The probe then measures every arm under the
    damage-weighted split, and ``scripts.m7_carcass_report`` completes at exit 0 with
    the carcass arm reading 1.0769 joint kills against a 1.033 control and encirclement
    *above* its control -- both clauses of the discriminator firing, on two arms
    replayed in the arena the milestone existed to change. Every other defect found here
    made the work look worse than it was. That one would have been the headline.

    ``traits`` had the identical hole from Milestone 5, ``metabolism`` from Milestone 3a
    and ``identity`` is Milestone 8's. With ``env`` -- the fifth, added late and
    argued at the foot of this docstring -- **five of the six blocks ``build_env``
    resolves are pinned here**, each on a run whose block **differs from the shipped
    default**, which is the only way the assertion can fail. The sixth is
    ``reproduction``, pinned instead by
    ``test_the_probe_replays_each_arm_in_its_own_reproduction_setting`` in
    ``tests/test_m9_reproduction.py``, against a
    synthetic run. ``m6_intent`` is here for the other direction: it records no
    carcass block at all and must resolve to the retired rule, because it is the
    reference column every Milestone 7 comparison is drawn against.

    Every run named here predates Milestone 8, so every one of them must resolve to
    ``visible=False`` -- the shipped default is ``visible=True``, so this column is the
    one that fails if ``identity=resolve_identity_config(run)`` is replaced by the
    default. That matters beyond bookkeeping: these arms' uniform-random controls are
    re-measured at 144 and asserted bit-identical to the frozen 136-wide ones, and a
    control replayed with the channel switched on would be a different arena wearing the
    reference's name.

    **``env`` was the fifth resolved block and it went unpinned far longer than the
    others.** Applying this function's own defect one line higher -- ``env`` taken from
    the shipped config instead of ``resolve_env_config(run)`` -- left the committed
    suite reporting 430 passed. Nothing here differed from the default in ``env``, so
    resolving the block and defaulting it were the same operation on every case above.
    ``m4_time_t400`` closes it: ``max_cycles`` 400 against the shipped 200, which is
    also the field a wrong ``env`` block would most quietly corrupt, since an arena
    replayed
    at half its episode length still produces every column.
    """
    from scripts.viewer_behaviour_probe import build_env

    blind = IdentityConfig(visible=False)
    # (run, carcass, traits, capture_energy, identity, max_cycles)
    cases = (
        (fixtures.arm("m7_carcass"), CARCASS, TraitConfig(), 70.0, blind, 200),
        (fixtures.arm("m7_carcass_lean"), LEAN, TraitConfig(), 70.0, blind, 200),
        (fixtures.arm("m6_intent"), CarcassConfig(), TraitConfig(), 70.0, blind, 200),
        (fixtures.arm("m6_intent_fast"), CarcassConfig(), HARE, 70.0, blind, 200),
        (
            fixtures.arm("tune_capture_e100"),
            CarcassConfig(),
            TraitConfig(),
            100.0,
            blind,
            200,
        ),
        # The env pin. Also the only case whose metabolism differs in a second field --
        # base_drain 3.25 against the shipped 8.0 -- because the Milestone 4 time sweep
        # held the energy task constant while lengthening the episode.
        (
            fixtures.arm("m4_time_t400"),
            CarcassConfig(),
            TraitConfig(),
            70.0,
            blind,
            400,
        ),
    )
    for run, carcass, traits, capture_energy, identity, max_cycles in cases:
        environment = build_env(run)
        assert environment.carcass == carcass, run
        assert environment.traits == traits, run
        assert environment.metabolism.capture_energy == capture_energy, run
        assert environment.identity == identity, run
        assert environment.max_cycles == max_cycles, run
        environment.close()


# --- What the report claims about the arithmetic ------------------------------


def test_the_strike_period_measures_the_cooldown_and_not_one_off_it() -> None:
    """Landings at 1, 11, 21 -- a gap of 10 and an elapsed 11, which are not the same.

    Every rate in the Milestone 7 premise table divides by this gap, and the difference
    between 10 and 11 has been mis-stated twice in this repository: ``_advance_timers``
    runs before the trigger gate, so a strike lands on the step after the cooldown
    expires and the elapsed time to a two-strike kill is one more than the gap between
    them. A harness that measured 11 as the period would report the split rule as
    slightly favourable rather than exactly neutral.
    """
    from scripts.m7_carcass_report import strike_period

    reading = strike_period()
    assert reading["first landing"] == 1.0
    assert reading["gap between landings"] == float(STRIKE_COOLDOWN_STEPS)
    assert reading["gaps agree"] == 1.0
    assert reading["landings"] > 2.0


def test_the_split_is_exactly_neutral_and_undivided_credit_is_exactly_2x() -> None:
    """The premise the milestone rests on, pinned as a test rather than a paragraph.

    This is the whole arithmetic of Milestone 7 and it is measured in the arena by
    ``scripts.m7_carcass_report``: a lone hunter lands two strikes a cooldown apart for
    one capture, a pair lands one strike each for a shared one. So the pair's reward per
    Predator per unit of time is the same as hunting alone under the damage-weighted
    split -- **1.00x, no gradient toward packing** -- and exactly twice it under
    undivided credit.

    Both numbers come from the arena rather than from this docstring, and the two
    together are what makes "the obstacle is arithmetic" a measurement. If the ratio
    under the split rule were ever above 1.0, eight mechanisms would have been failing
    against an incentive that existed.
    """
    from scripts.m7_carcass_report import premise, strike_period

    duels = premise(strike_period()["gap between landings"])
    for rule, expected in (("split", 1.0), ("undivided", 2.0)):
        alone = duels[f"{rule}, alone"]
        pair = duels[f"{rule}, pair"]
        assert alone["my strikes per kill"] == 2.0, rule
        assert pair["my strikes per kill"] == 1.0, rule
        ratio = pair["my reward per 100 steps"] / alone["my reward per 100 steps"]
        assert ratio == pytest.approx(expected, abs=1e-9), rule
    # And the food, which is the other half of the change: the split feeds a pair half a
    # carcass each, ``carcass_share`` 1.0 feeds them both a whole one.
    assert duels["split, pair"]["my carcass energy per kill"] == pytest.approx(
        0.5 * duels["split, alone"]["my carcass energy per kill"], rel=0.02
    )
    assert duels["undivided, pair"]["my carcass energy per kill"] == pytest.approx(
        duels["undivided, alone"]["my carcass energy per kill"], rel=1e-6
    )
