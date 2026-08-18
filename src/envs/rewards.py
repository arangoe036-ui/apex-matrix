"""Adversarial reward functions for the Apex Matrix arena.

Per-step occurrences (captures, grazing, failed strikes) are collected by the
environment into :class:`RewardEvents` and consumed here, keeping the physics
and the reward shaping separable.

Both proximity coefficients are **0.0** as of Milestone 3b. That is a control, not
neglect: each was measured to pay the same share of return for a trained and for a
uniform random policy, so neither carries information about behaviour and both
would confound the damage experiment. The constants, the functions and their tests
are all retained; only the price is zero. See :data:`PACK_PROXIMITY_COEF`.

Because the price is zero, :func:`compute_rewards` does not call either bonus at
all -- building the two distance matrices to multiply them by 0.0 was 74.5% of the
function at the 96 agent roster. The functions stay, their tests stay, and setting
either coefficient back to a non-zero value re-enables its term with no other edit.

Both coordination terms exist twice, deliberately.
:func:`pack_proximity_bonus` and :func:`herd_proximity_bonus` are the readable
per-agent definitions; :func:`pack_proximity_bonuses` and
:func:`herd_proximity_bonuses` compute the same quantities for a whole team in
one pass and are what :func:`compute_rewards` actually calls, because the
per-agent form rebuilds the position matrices once per agent and was the largest
single cost in the step at a 96 agent population.
``test_batched_pack_proximity_matches_the_reference_implementation`` and
``test_batched_herd_proximity_matches_the_reference_implementation`` hold each
pair together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.envs.observation import PREDATOR, PREY, AgentState, WorldState

# --- Predator coefficients --------------------------------------------------
# What one capture is worth to one contributor. How many contributors are paid it
# is :class:`~src.envs.core_env.CarcassConfig`'s question rather than this
# constant's: at the committed default the predators that damaged the prey divide
# it in proportion to damage dealt, so one dead prey pays exactly this much in
# total however many worked on it, and under ``undivided_capture_credit`` every
# contributor is paid this much in full -- a pack kill feeds the whole pack. See
# RewardEvents.capture_credit and ``ApexMatrixEnv._apply_damage``.
CAPTURE_REWARD = 10.0
# Zero, and a control rather than tuning. Measured over 30 held-out layouts with
# scripts/reward_decomposition.py, this term paid 72.8% of net predator return --
# and the prey mirror of it paid 51.4% trained against 51.5% for a uniform random
# policy on the same layouts. A quantity a random control reproduces carries no
# information about behaviour, so both terms are priced at nothing while the
# damage mechanic is under test: if packs appear while proximity pays zero, the
# damage mechanic caused it. The constant, the functions and their tests all
# remain, so re-pricing is one number.
PACK_PROXIMITY_COEF = 0.0
PREDATOR_ENERGY_DECAY = -0.01

# --- Prey coefficients ------------------------------------------------------
PREY_SURVIVAL_REWARD = 0.05
GRAZING_REWARD = 2.0
EVASION_REWARD = 1.0
DEATH_PENALTY = -10.0
# Prey earn this for grouping with allies, but only while a predator is close
# enough to be a threat.
#
# It is 10x PACK_PROXIMITY_COEF, and the baseline that ratio was set against was
# wrong. The predators' encirclement term fires on 23.6% of steps and pays
# +0.0096/step -- 1.92 points per 200-step episode against +10 for a capture.
# That was quoted as "~3% of a trained predator's return"; the correct figure is
# 13.3%. The error was 1.92 / 57.8 instead of 1.92 / 14.46, a per-agent numerator
# over a team-total denominator, wrong by exactly the 4-predator roster size. So
# this coefficient is 10x a number that was already 4x too small.
#
# The finding it was chosen from survives the correction and is strengthened by
# it. Measured on runs/m3a_balance/seed0 over 30 held-out layouts with
# scripts/reward_decomposition.py, this term pays 51.4% of net prey return and
# 32.6% of gross positive reward -- against 51.5% and 29.9% for a random-action
# control on the same layouts. Paying half of return for cohesion
# indistinguishable from chance is stronger evidence that the mechanism fails
# than paying the intended amount would have been.
#
# Zeroed in Milestone 3b for the reason above: 51.4% of net prey return against
# 51.5% for a random control is not a property of the policy, and a term that
# large would confound the damage experiment even if it were. Never pay for
# geometry -- pay for the outcome of cooperating. See PACK_PROXIMITY_COEF.
HERD_PROXIMITY_COEF = 0.0

# --- Reproduction -----------------------------------------------------------
# What one birth is worth to one parent, and it is paid to **both** of them rather than
# divided between them. Milestone 9.
#
# The reason it has to be paid at all is the whole of M9.3. Under per-agent return
# reproduction is **altruistic**: the parents pay energy, and the mother pays speed for
# ``gestation_steps``, while the benefit -- a living agent collecting its own reward --
# accrues to a *third* agent. So an unpaid mechanic is pure cost to everyone who uses
# it, and the arm that ran it would measure nothing. In evolution reproductive success
# IS fitness, and this is that, priced.
#
# 10.0, which is CAPTURE_REWARD exactly and the negative of DEATH_PENALTY, because the
# claim being made is that a birth is the direct analogue of a capture and not a
# separately tuned quantity. Not divided, unlike a shared capture: a carcass has finite
# mass and two wolves splitting one is arithmetic, while two parents of one offspring
# have each had one offspring.
#
# **Why this is expected to work where the proximity terms did not.** Those paid for a
# STATE -- being near an ally -- which a uniform-random policy collects at the same
# rate, and measured, they paid a random policy 51.5% of return against a trained one's
# 51.4%. This pays for an OUTCOME the agent caused, like a capture or a graze, both of
# which did shape behaviour. That is the reasoning and not a guarantee; if births stay
# flat with it on, that is the finding.
#
# Whether it is paid at all is ``ReproductionConfig.offspring_credit``; what it is worth
# is here, out of every config file's reach, exactly as ``undivided_capture_credit``
# decides how many contributors are paid CAPTURE_REWARD and nothing reachable decides
# what CAPTURE_REWARD is.
OFFSPRING_REWARD = 10.0

# --- Shared ------------------------------------------------------------------
# Half of DEATH_PENALTY, and that ratio is the point: Prey must fear predators
# more than hunger, or being eaten stops being worth avoiding.
STARVATION_PENALTY = -5.0
# Paid once, at truncation, on whatever energy a surviving agent still holds:
# 3.0 points at MAX_ENERGY against 10.0 for a whole capture and 2.0 for a graze.
# The staged precursor to reproduction, and deliberately cheap. Without it,
# surviving on an empty stomach scores exactly as well as surviving on a full
# one, so there is no reason to eat past bare survival -- and when reproduction
# arrives, stored energy converts into offspring instead of into points. If prey
# still will not seek food while hoarding it demonstrably pays, the problem was
# never motivation, which is worth knowing before paying for an architecture
# change. Scaled against the real numbers: prey net return is of order 10 per
# agent-episode, so a payout worth a fraction of one capture is meaningful and
# one worth 50 points would simply replace the objective.
#
# It lives here rather than in the ``metabolism:`` config block on purpose. It
# prices a reward, and no reward coefficient in this project is reachable from a
# YAML file -- test_the_trainer_exposes_no_reward_coefficient enforces that for
# every numeric constant in this module, this one included.
SURVIVAL_ENERGY_COEF = 0.03

# Radius within which allied predators count as encircling the same prey.
PACK_RADIUS = 25.0
# Radius within which allied prey count as herding together, mirroring
# PACK_RADIUS, and the range at which a predator makes the herd bonus payable at
# all. Unconditional grouping must not pay, or Prey huddle in a corner and
# ignore the food they now need to survive.
HERD_RADIUS = 25.0
HERD_THREAT_RADIUS = 30.0


@dataclass
class RewardEvents:
    """Discrete things that happened to one agent during one decision step."""

    # Kills finished this step, attributed to the predator that dealt the most
    # damage over the victim's lifetime (ties to the lower world row). A
    # bookkeeping count, not the payout: exactly one predator is credited per dead
    # prey, so a team's ``captures`` still equals prey deaths by predation and the
    # captures/episode metric still means "kills". Nothing is paid from it.
    captures: int = 0
    # What is paid, in units of CAPTURE_REWARD, summed over the prey that died
    # this step. A predator that dealt no damage scores 0.0 and receives nothing at
    # any setting, so scavenging a teammate's work is never a strategy. What a
    # contributor scores is :class:`~src.envs.core_env.CarcassConfig`'s question:
    #
    # * the damage-weighted split (the committed default) -- a lone killer scores
    #   1.0 and two equal contributors 0.5 apiece, so credit over one dead prey
    #   sums to exactly 1.0 and one kill pays exactly one CAPTURE_REWARD.
    # * ``undivided_capture_credit`` -- every contributor scores a full 1.0, so
    #   credit over one dead prey sums to the number of predators that worked on
    #   it. A pack kill feeds the whole pack.
    #
    # The split was meant to make packing pay without paying for proximity: two
    # wolves at half a capture each kill far faster than one wolf at a whole one, so
    # the capture *rate* rises. Milestone 7 exists because that arithmetic is
    # neutral rather than positive -- half a capture in half the time is the same
    # rate as a whole one in full time -- and undivided credit is what makes the
    # rate advantage a reward advantage. Never ``captures``, which is a count.
    capture_credit: float = 0.0
    # Effective damage this predator landed this step, i.e. clipped to what the
    # victim had left. Zero for prey. Not paid for -- a wound that never converts
    # earns nothing -- and carried only so a landed strike can be told from a
    # missed one now that landing one no longer implies a kill.
    damage_dealt: float = 0.0
    grazed: bool = False
    evaded_strike: bool = False
    captured: bool = False
    # Ran out of energy and then health. Counted apart from ``captured`` all the
    # way through: a team that mostly starves and a team that is mostly eaten are
    # different outcomes and must not be reported as one death count.
    starved: bool = False
    # --- Milestone 9 -------------------------------------------------------
    # Offspring this agent GAVE BIRTH TO this step, i.e. one per newborn, credited to
    # the mother only. The exact analogue of ``captures``: a bookkeeping count, so a
    # team's births equal the newborns that joined it, and nothing is paid from it.
    # It is counted at every setting, which is what makes Stage A -- the arm that pays
    # nothing -- a measurable control rather than an empty one.
    births: int = 0
    # What is paid, in units of OFFSPRING_REWARD, summed over the births this agent
    # parented this step. **Both** parents score a full 1.0 per birth, because
    # reproductive success is fitness for each of them separately rather than a quantity
    # to be divided -- unlike a carcass, which has finite mass and is why
    # ``capture_credit`` can be a fraction. Zero unless
    # ``ReproductionConfig.offspring_credit`` is set, which is the Stage A/Stage B
    # lever.
    offspring_credit: float = 0.0
    # This agent mated this step. Not paid for at any setting: what is priced is the
    # birth, which is an outcome the agent caused, and never the act, which is a state
    # it was in -- the distinction that separates CAPTURE_REWARD and GRAZING_REWARD,
    # which both shaped behaviour, from the two proximity coefficients, which did not.
    mated: bool = False
    # This agent's gestation completed and there was no dormant roster row for the
    # newborn to land in, so the birth failed. She stays pregnant, keeps paying
    # ``pregnant_speed_scale``, and retries on the next step. A population pressing its
    # own cap is a finding, so this is counted rather than swallowed.
    birth_failed: bool = False
    # Energy still held at truncation by an agent that survived to it, and zero on
    # every other step and for anything that died. Priced by SURVIVAL_ENERGY_COEF.
    final_energy: float = 0.0


def pack_proximity_bonus(agent: AgentState, world: WorldState) -> float:
    """Return the un-scaled encirclement bonus for a predator.

    For every prey inside ``PACK_RADIUS`` of ``agent``, count the allied
    predators that are also inside ``PACK_RADIUS`` of that prey and weight the
    contribution by how tightly ``agent`` itself is closing in. The result is
    therefore zero for a lone hunter and grows as the pack converges.
    """
    if not agent.is_predator:
        return 0.0

    prey_rows = world.team_rows(PREY)
    if not prey_rows.size:
        return 0.0

    prey_positions = world.positions[prey_rows]
    distances = np.sqrt(np.sum((prey_positions - agent.position) ** 2, axis=1))
    in_range = distances <= PACK_RADIUS
    if not in_range.any():
        return 0.0

    ally_rows = world.team_rows(PREDATOR)
    ally_rows = ally_rows[ally_rows != agent.row]
    if not ally_rows.size:
        return 0.0

    ally_positions = world.positions[ally_rows]
    gaps = np.sqrt(
        np.sum((prey_positions[:, None, :] - ally_positions[None, :, :]) ** 2, axis=2)
    )
    encircling = np.count_nonzero(gaps <= PACK_RADIUS, axis=1)
    weights = 1.0 - distances / PACK_RADIUS
    return float(np.sum(encircling[in_range] * weights[in_range]))


def pack_proximity_bonuses(world: WorldState) -> NDArray[np.float64]:
    """Return every agent's encirclement bonus, indexed by world row.

    Same quantity as :func:`pack_proximity_bonus`, computed for the whole pack
    from one predator x prey distance matrix. A predator's allies are the other
    living predators, so the per-prey encirclement count is the column total
    minus the predator's own contribution -- no per-predator matrix rebuild, and
    no need to special-case the lone hunter, who subtracts himself to zero.

    Prey rows and dead rows are zero.
    """
    bonuses = np.zeros(len(world.agent_ids), dtype=np.float64)
    predator_rows = world.team_rows(PREDATOR)
    prey_rows = world.team_rows(PREY)
    if not predator_rows.size or not prey_rows.size:
        return bonuses

    offsets = (
        world.positions[prey_rows][None, :, :]
        - world.positions[predator_rows][:, None, :]
    )
    distances = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
    in_range = distances <= PACK_RADIUS
    encircling = np.count_nonzero(in_range, axis=0)[None, :] - in_range
    weights = 1.0 - distances / PACK_RADIUS
    bonuses[predator_rows] = np.sum(
        np.where(in_range, encircling * weights, 0.0), axis=1
    )
    return bonuses


def _herd_normalizer(world: WorldState) -> float:
    """Return the ally count the herd bonus is divided by.

    The **full** prey roster minus one, not the living subset, so the divisor is
    fixed for the whole episode. Dividing by the survivors instead would raise
    every remaining prey's bonus as its allies died, which is the opposite of
    what the term is for: two prey left alive are not a herd.
    """
    return float(max(world.team_rows(PREY, alive_only=False).size - 1, 1))


def herd_proximity_bonus(agent: AgentState, world: WorldState) -> float:
    """Return the un-scaled herd bonus for one prey.

    The fraction of the prey roster that is close to ``agent``, weighted by how
    close, and **zero unless a living predator is inside**
    ``HERD_THREAT_RADIUS``. The gate is the whole design: grouping is only worth
    paying for when there is something to group against.

    The result lies in ``[0, 1]``, so the coefficient is directly comparable to
    the per-step magnitudes the rest of this module deals in.
    """
    if agent.is_predator:
        return 0.0

    predator_rows = world.team_rows(PREDATOR)
    if not predator_rows.size:
        return 0.0
    threats = np.sqrt(
        np.sum((world.positions[predator_rows] - agent.position) ** 2, axis=1)
    )
    if threats.min() > HERD_THREAT_RADIUS:
        return 0.0

    ally_rows = world.team_rows(PREY)
    ally_rows = ally_rows[ally_rows != agent.row]
    if not ally_rows.size:
        return 0.0

    gaps = np.sqrt(np.sum((world.positions[ally_rows] - agent.position) ** 2, axis=1))
    closeness = np.maximum(0.0, 1.0 - gaps / HERD_RADIUS)
    return float(np.sum(closeness) / _herd_normalizer(world))


def herd_proximity_bonuses(world: WorldState) -> NDArray[np.float64]:
    """Return every agent's herd bonus, indexed by world row.

    Same quantity as :func:`herd_proximity_bonus`, computed for the whole herd
    from one prey x prey and one prey x predator distance matrix. Predator rows
    and dead rows are zero.
    """
    bonuses = np.zeros(len(world.agent_ids), dtype=np.float64)
    prey_rows = world.team_rows(PREY)
    predator_rows = world.team_rows(PREDATOR)
    if not prey_rows.size or not predator_rows.size:
        return bonuses

    threats = world.positions[predator_rows][None, :, :] - (
        world.positions[prey_rows][:, None, :]
    )
    threatened = np.sqrt(np.einsum("qpd,qpd->qp", threats, threats)).min(axis=1) <= (
        HERD_THREAT_RADIUS
    )

    offsets = (
        world.positions[prey_rows][None, :, :] - world.positions[prey_rows][:, None, :]
    )
    gaps = np.sqrt(np.einsum("qrd,qrd->qr", offsets, offsets))
    closeness = np.maximum(0.0, 1.0 - gaps / HERD_RADIUS)
    # A prey is not its own ally, and at zero distance it would contribute the
    # maximum weight, so the diagonal is removed rather than merely ignored.
    np.fill_diagonal(closeness, 0.0)
    bonuses[prey_rows] = np.where(
        threatened, closeness.sum(axis=1) / _herd_normalizer(world), 0.0
    )
    return bonuses


def predator_reward(
    agent: AgentState,
    world: WorldState,
    events: RewardEvents,
    pack_bonus: float | None = None,
) -> float:
    """Return the step reward for a Predator agent.

    The capture term is ``CAPTURE_REWARD * events.capture_credit``, and how much
    credit a contributor holds is decided in
    :meth:`~src.envs.core_env.ApexMatrixEnv._apply_damage` from
    :class:`~src.envs.core_env.CarcassConfig`: a damage-weighted share of one
    capture at the committed default, a full capture each under
    ``undivided_capture_credit``. This function is deliberately blind to which --
    the reward module prices events and the arena decides what happened, which is
    the separation its own docstring claims. ``PACK_PROXIMITY_COEF`` is 0.0 and that
    term is therefore identically zero; the argument stays because the function and
    its tests do, and because re-pricing must remain one number.

    Args:
        agent: The scoring predator.
        world: Current simulation state.
        events: What happened to ``agent`` this step.
        pack_bonus: Pre-computed encirclement bonus from
            :func:`pack_proximity_bonuses`; derived here when omitted.
    """
    if events.starved:
        return float(STARVATION_PENALTY)
    if pack_bonus is None:
        pack_bonus = pack_proximity_bonus(agent, world)
    # ``capture_credit``, never ``captures``. The count credits one predator per
    # dead prey for metric purposes; the credit is what each contributor's damage
    # actually earned, and paying from the count would hand the whole kill to the
    # finisher and nothing to the ally that did half the work.
    reward = CAPTURE_REWARD * events.capture_credit
    reward += OFFSPRING_REWARD * events.offspring_credit
    reward += PACK_PROXIMITY_COEF * pack_bonus
    reward += SURVIVAL_ENERGY_COEF * events.final_energy
    reward += PREDATOR_ENERGY_DECAY
    return float(reward)


def prey_reward(
    agent: AgentState,
    world: WorldState,
    events: RewardEvents,
    herd_bonus: float | None = None,
) -> float:
    """Return the step reward for a Prey agent.

    A prey that died receives only that death's penalty for the step; survival,
    foraging, herding credit and the end-of-episode energy payout are all mutually
    exclusive with dying. Predation is tested first, and pays twice what starvation
    does, because a prey that feared hunger more than predators would have no
    reason to run.

    The two causes cannot co-occur: a prey that starved died inside the physics
    loop, so it is no longer a strike target when triggers resolve.

    ``HERD_PROXIMITY_COEF`` is 0.0, so the herd term is identically zero; see the
    module docstring for why that is a control rather than a removal.

    Args:
        agent: The scoring prey.
        world: Current simulation state.
        events: What happened to ``agent`` this step.
        herd_bonus: Pre-computed herd bonus from
            :func:`herd_proximity_bonuses`; derived here when omitted.
    """
    if events.captured:
        return float(DEATH_PENALTY)
    if events.starved:
        return float(STARVATION_PENALTY)
    if herd_bonus is None:
        herd_bonus = herd_proximity_bonus(agent, world)

    reward = PREY_SURVIVAL_REWARD
    reward += OFFSPRING_REWARD * events.offspring_credit
    reward += GRAZING_REWARD * float(events.grazed)
    reward += EVASION_REWARD * float(events.evaded_strike)
    reward += HERD_PROXIMITY_COEF * herd_bonus
    reward += SURVIVAL_ENERGY_COEF * events.final_energy
    return float(reward)


def _zero_bonuses(world: WorldState) -> NDArray[np.float64]:
    """Return an all-zero per-row bonus vector for a coefficient priced at zero."""
    return np.zeros(len(world.agent_ids), dtype=np.float64)


def compute_rewards(
    world: WorldState, events: dict[str, RewardEvents]
) -> dict[str, float]:
    """Return per-agent rewards for every agent present in ``events``.

    Each proximity term is skipped outright while its coefficient is 0.0. Both are,
    since Milestone 3b's B4 control, and building the two distance matrices anyway
    cost **111.0 us of the 143.5 us** ``compute_rewards`` spent per step at the 96
    agent roster -- 74.5% of the function, and essentially the whole 6.7% throughput
    regression Milestone 3b introduced -- to multiply the result by zero. B4 requires
    keeping the constants, the functions and their tests, not calling them per step
    for nothing; ``scripts/proximity_counterfactual.py`` and the coefficient tests
    call them directly, so nothing that measures them is affected. Re-pricing either
    coefficient re-enables its term with no other edit.
    """
    pack = (
        pack_proximity_bonuses(world) if PACK_PROXIMITY_COEF else _zero_bonuses(world)
    )
    herd = (
        herd_proximity_bonuses(world) if HERD_PROXIMITY_COEF else _zero_bonuses(world)
    )
    index = world.agent_index
    is_predator = world.is_predator
    agents = world.agents

    rewards: dict[str, float] = {}
    for agent_id, agent_events in events.items():
        row = index[agent_id]
        if is_predator[row]:
            rewards[agent_id] = predator_reward(
                agents[agent_id], world, agent_events, pack_bonus=pack[row]
            )
        else:
            rewards[agent_id] = prey_reward(
                agents[agent_id], world, agent_events, herd_bonus=herd[row]
            )
    return rewards
