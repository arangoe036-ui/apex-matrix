"""PettingZoo ``ParallelEnv`` implementation of the Apex Matrix arena.

The arena is a 200m x 200m continuous plane holding two adversarial
populations, circular obstacle nodes that block both movement and line of
sight, and consumable food nodes. Physics run at 30 Hz while policies act at
10 Hz, i.e. each call to :meth:`ApexMatrixEnv.step` advances three physics
ticks with the action held constant (frame skip = 3).

Action channels: the space is ``Box(-1, 1, (4,))`` throughout, and channels 2
(sprint) and 3 (strike or consume) are read as gates that fire above
``TRIGGER_THRESHOLD``.

The world is structure-of-arrays (see :class:`src.envs.observation.WorldState`).
Actions arriving as a dict are marshalled once per decision step into an
``(n, 4)`` array, and physics, physiology and trigger resolution then advance
the whole population with array operations. Nothing in the step path iterates
agents in Python.

Run ``python -m src.envs.core_env`` for a 10 second Pygame debug window driven
by random actions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from src.envs.observation import (
    AGENT_RADIUS,
    ARENA_SIZE,
    MAX_ENERGY,
    MAX_HEALTH,
    MAX_RAY_RANGE,
    MAX_STAMINA,
    MOVING_SPEED_EPS,
    NEVER_STRUCK,
    OBS_DIM,
    PREDATOR,
    PREY,
    STRIKE_COOLDOWN_STEPS,
    STRIKE_RANGE,
    EntityType,
    IdentityConfig,
    ReproductionConfig,
    SEX_FEMALE,
    SEX_MALE,
    SEX_NONE,
    TraitConfig,
    WorldState,
    beam_directions,
    build_global_state,
    build_observations,
    cast_rays,
    collect_occluders,
    global_state_dim,
)
from src.envs.rewards import RewardEvents, compute_rewards

ACTION_DIM = 4

# --- Simulation cadence -----------------------------------------------------
SIM_HZ = 30.0
DECISION_HZ = 10.0
FRAME_SKIP = int(SIM_HZ // DECISION_HZ)
DT = 1.0 / SIM_HZ

# --- Locomotion -------------------------------------------------------------
THRUST_ACCEL = 20.0
TURN_RATE = math.pi
LINEAR_DRAG = 1.2
TRIGGER_THRESHOLD = 0.5
STAMINA_DRAIN = 6.0
STAMINA_REGEN = 4.0
TWO_PI = 2.0 * math.pi
LINEAR_DAMPING = max(0.0, 1.0 - LINEAR_DRAG * DT)
# The speed the integrator converges to at full thrust, and **it is not any of the
# ceilings**: ``v <- (v + THRUST_ACCEL * DT) * LINEAR_DAMPING`` has the fixed point
# below, which is 16.0 m/s at the shipped constants. That sits above the 12.0 cruise
# ceiling and **below** the 19.2 sprint one, so the sprint ceiling has never bound
# anything and a ceiling raised past 16.0 buys no speed at all. Milestone 5's arms
# are placed under it for exactly that reason; see :class:`TraitConfig` and
# ``scripts/m5_hare_report.py``, which measures this in the arena rather than
# trusting the algebra. Derived, not a tunable: it moves only if THRUST_ACCEL or
# LINEAR_DRAG moves.
DRAG_LIMITED_SPEED = THRUST_ACCEL * DT * LINEAR_DAMPING / (1.0 - LINEAR_DAMPING)

# --- Interaction ------------------------------------------------------------
STRIKE_ARC_COS = math.cos(math.radians(60.0))
EVASION_RADIUS = 12.0
CONSUME_RANGE = 4.0
DAY_LENGTH_STEPS = 600
# Metres a food node keeps clear of every obstacle, at spawn and at respawn.
FOOD_CLEARANCE = 2.0


# --- Metabolism -------------------------------------------------------------


@dataclass(frozen=True)
class MetabolismConfig:
    """Energy, starvation, exhaustion and damage constants, shared by both teams.

    Every rate here is per **simulated second**, and every one of them has to be
    read against a 20 second episode: 200 decision steps at ``DECISION_HZ`` =
    10 Hz. That clock is the reason this class exists. The retired
    ``PREDATOR_ENERGY_DRAIN = 1.0`` cost a Predator 20 of its 100 energy over a
    whole episode, there was no refill path at all, and Prey energy never moved
    -- so the HUD displayed a survival system that was not implemented.

    From full energy, with the defaults below:

    * resting: ``base_drain - rest_regen`` = 6.5/s, empty at step 154 of 200
    * moving: ``base_drain + move_drain`` = 9.5/s, empty at step 106
    * sprinting: ``+ sprint_drain`` = 13.5/s, empty at step 75
    * then ``starvation_health_drain`` = 30/s spends 100 health in 3.3 s

    Measured end to end on this arena, an agent that never eats dies at step
    **139 of 200** if it moves (69.5%, which is the 70-80% the design asks for),
    at 108 if it sprints, and at 187 if it only rests.

    **Rest regeneration is strictly less than the baseline drain.** That is the
    load-bearing property, not an incidental choice of numbers: resting buys
    time and stamina and never survival, so net energy always declines and a
    resting agent starves anyway. :meth:`__post_init__` refuses any set of rates
    that breaks it, because the ``metabolism:`` block exists precisely so someone
    tunes these numbers in a YAML file, and a YAML file is where the property was
    unguarded: ``rest_regen: 12.0`` in ``configs/default.yaml`` made resting a net
    gain, let an agent that never ate reach full energy, and left the whole suite
    green.
    """

    # Energy, per simulated second. base_drain is paid by every living agent on
    # every tick; rest_regen offsets part of it while stopped, move_drain and
    # sprint_drain add to it with effort.
    base_drain: float = 8.0
    rest_regen: float = 1.5
    move_drain: float = 1.5
    sprint_drain: float = 4.0
    # The only two refill paths in the arena: Predators eat Prey, Prey eat food.
    # Neither team has any other way back up, which is what "both sides must
    # eat" means mechanically. How a kill's energy is shared out among the
    # predators that worked on it is :class:`CarcassConfig`'s question, not this
    # field's: at the committed default it is **split by damage share**, so a
    # predator that contributed nothing is fed nothing -- which stays true at
    # every setting of ``carcass_share``.
    #
    # Both raised in Milestone 3b to move the dominant selection pressure off
    # foraging. A moving agent burns base_drain + move_drain = 9.5/s over a 20 s
    # episode, i.e. 190 against a starting 100, so it must eat 90. At 70 per kill
    # a predator breaks even on 1.29 kills against a per-capita supply of 2 (8
    # prey / 4 predators), rather than the ~2.0 it needed at 60 -- which put the
    # median predator exactly on the survival threshold and killed about half of
    # them by construction. At 55 per graze a prey breaks even on 1.64 grazes.
    capture_energy: float = 70.0
    graze_energy: float = 55.0
    # Health per second at zero energy. A grace period rather than an instant
    # kill, so a policy can associate eating with surviving: dying outright at
    # step 180 says nothing about which of 180 decisions was the wrong one.
    starvation_health_drain: float = 30.0
    # Stamina exhaustion. Thrust and turn authority are at full above
    # exhaustion_threshold (a fraction of MAX_STAMINA) and fall linearly to
    # these floors at zero stamina. A ramp, not a cliff: stamina_ratio is
    # observation index 2, and a step discontinuity in the dynamics is not
    # something a policy can learn to sit just above.
    exhaustion_threshold: float = 0.2
    exhausted_thrust_scale: float = 0.4
    exhausted_turn_scale: float = 0.5
    # Decision steps a consumed food node stays dark before reappearing at a
    # freshly sampled obstacle-free position.
    #
    # 25, between Milestone 3a's 30 and 3b's 20, and pulled back because 3b
    # overshot: 8 prey ate 26.8 nodes an episode at 55 energy apiece, i.e. 1,476
    # energy against the 720 the team needs past its starting stock -- **2.05x**
    # its own requirement, most of it wasted against the MAX_ENERGY cap. Food
    # throughput scales with num_food and inversely with this, so 14 nodes at 25
    # steps is 0.62x of 3b's 18 at 20 and lands the team near 1.3x of need:
    # foraging is no longer free, and prey are not pushed back into 3a's
    # starvation regime either.
    food_respawn_steps: int = 25
    # --- Damage ------------------------------------------------------------
    # Health a landed strike removes, clipped to what the victim has left. Two
    # landed strikes kill a healthy prey; one wounds it.
    #
    # There is deliberately **no "N predators required simultaneously" gate**. A
    # hard gate makes the kill rare and therefore unlearnable, which is the same
    # sparse-reward trap that made a 120 m arena untrainable. Damage gives a
    # smooth gradient instead: a lone wolf can kill, slowly -- two resolved
    # strikes are STRIKE_COOLDOWN_STEPS = 10 decision steps apart, measured, not
    # the 11 this comment used to claim -- and two wolves kill in one step. That
    # difference in *rate*, against a reward split by damage, is the whole
    # incentive to pack.
    #
    # 65.0 rather than Milestone 3b's 50.0, and the reason is arithmetic rather
    # than taste. At 50.0 two strikes kill only a Prey that healed **nothing**
    # in between, so a kill cost 2.77 landed strikes (pooled over 3 seeds and 30
    # held-out layouts each; 2.96 as a mean of per-seed ratios) and Predator income
    # collapsed: return went to -1.59 and starvation outnumbered predation
    # 3.21 : 1. At 65.0 two strikes are lethal unless the Prey healed 30 health
    # between them -- 100 regenerating decision steps past a 20 step delay -- so a
    # lone kill is 2 strikes in every reachable case. The cost, stated because it
    # is real: the lone-wolf kill falls from ~21 decision steps to 11, so the
    # pack's rate advantage narrows from 21:1 to 11:1. Predator viability was
    # the binding constraint.
    strike_damage: float = 65.0
    # Health per second recovered by an agent that has not been struck for
    # health_regen_delay decision steps and is not starving.
    #
    # **Regeneration is not optional.** Without it damage is a ratchet: every
    # prey that is ever touched dies eventually regardless of what it does, which
    # would reintroduce the mutual-starvation failure of Milestone 3a in a new
    # costume and make evasion worthless. With it, a prey that breaks contact and
    # stays clear heals -- at strike_damage 65.0 and 3.0/s that is 21.7 s to undo one
    # strike, **longer than the 20 s episode**, so escaping is worth something and a
    # wound is never cheap. It was 16.7 s at Milestone 3b's 50.0 damage; the figure
    # is a consequence of strike_damage and moves with it.
    health_regen: float = 3.0
    health_regen_delay: int = 20
    # Speed cap and thrust authority at zero health, ramping linearly to full at
    # full health -- the same shape as the stamina exhaustion ramp, and applied on
    # top of it.
    #
    # **A wounded prey has to actually slow down**, or damage carries no tactical
    # consequence and there is nothing for a pack to discover: the first strike
    # would be worth exactly its own arithmetic and never an easier second one. At
    # 0.4 a once-struck prey (35 health at strike_damage 65.0) keeps 61% of its
    # speed -- it was 70% at Milestone 3b's 50.0 damage, and the figure is a
    # consequence of strike_damage rather than of this floor. It applies to both
    # teams, so a starving agent -- whose health is also falling -- slows too; that
    # is a real consequence of the shared health pool and is left symmetric rather
    # than special-cased by team.
    wounded_speed_floor: float = 0.4
    # --- The price of a swing ------------------------------------------------
    # Energy a Predator pays to resolve a strike, charged on the **attempt** and
    # never on the hit: a swing into empty space costs exactly what a swing into
    # a Prey costs. Paying only for hits would reward the behaviour under test.
    #
    # 0.0 is a control, not a tuned default. Through Milestone 3c the only cost
    # of a swing was a 10 step cooldown, so at a 9.5% hit rate the return to
    # gating the trigger was near zero *by construction* -- which is one of the
    # two live explanations for why packs do not form, and the one this field
    # exists to separate. Milestone 3d sweeps it; while the sweep is unruled the
    # shipped arena stays the one every Milestone 3c figure was measured in.
    #
    # Calibration is measured rather than assumed, because the mechanism is
    # uninformative on both sides of it: price a swing above its expected return
    # and Predators simply stop swinging, which teaches nothing. The expected
    # energy return of one **attempt** is ``capture_energy * kills / attempts``
    # -- 70.0 * 6.083 / 156.917 = **2.71 energy**, over 12 held-out layouts x 3
    # seeds of the control arm (per seed 3.92 / 1.52 / 2.54). The denominator is
    # attempts and the numerator is kills, so wounds on Prey that never died are
    # paid for and earn nothing, which is what makes 2.71 smaller than the 3.3
    # obtained from ``strikes per victim``.
    #
    # And 2.71 is still too high, because the payout is capped: ``_apply_damage``
    # credits ``min(MAX_ENERGY, energy + capture_energy * share)``, and 38 of 88
    # credited capture-steps land exactly on the cap, so only 79.6-80.1% of
    # nominal capture energy is ever banked. The realized return is **2.16-2.17
    # energy per attempt**, reported as an interval because the drain inside the
    # step is bounded rather than observable. ``scripts/m3d_swing_value.py``
    # measures both figures; neither is quoted here on trust.
    #
    # A Predator holding less than this cannot swing at all; see
    # :meth:`ApexMatrixEnv._resolve_strikes` for what the refusal costs it.
    strike_energy_cost: float = 0.0

    def __post_init__(self) -> None:
        """Reject any rates under which resting energy does not fall.

        The one design property a config file can silently destroy. Enforced on
        the net rest rate rather than on the two fields separately, so it holds
        whichever of them was edited:

        * ``base_drain - rest_regen < 0`` -- resting is a net **gain**, and an
          agent that never eats climbs to full energy and survives the episode.
        * ``base_drain - rest_regen == 0`` while a drain is configured -- resting
          is exactly flat, which is survival by another route.

        The single admitted equality is ``base_drain == rest_regen == 0``: that is
        metabolism switched off wholesale, the pre-Milestone-3a arena in which
        nothing drained and nothing could starve. It is the control
        ``test_metabolic_rates_are_set_against_a_twenty_second_episode`` needs in
        order to show its own assertions can fail, and it is visible as an absence
        of metabolism rather than as a plausible-looking rate.

        Two more properties are refused here for the same reason -- both are
        Milestone 3b's, and both would leave the whole suite green:

        * ``strike_damage <= 0`` -- strikes stop killing, no prey ever dies of
          predation, and the arms race silently becomes a starvation study.
        * healing outpacing a lone attacker. A predator resolves one strike every
          ``STRIKE_COOLDOWN_STEPS`` decision steps -- **10, not 11**; landing steps
          measure as ``[1, 11, 21, 31, ...]`` with every gap 10, because
          :meth:`ApexMatrixEnv._advance_timers` runs before the trigger gate -- and
          exactly ``STRIKE_COOLDOWN_STEPS - health_regen_delay`` of those steps
          regenerate anything. If the victim heals a whole strike's worth inside
          that cycle then a lone wolf can never kill, packing is not an advantage
          but the only possibility, and the sparse-reward trap this design exists to
          avoid is back.

        Milestone 3d adds one of the same shape at each end of its own rate. A
        ``strike_energy_cost`` at or above ``MAX_ENERGY`` means no Predator can
        afford a swing even on a full stomach, so nothing dies of predation and
        the arms race becomes a starvation study by a second route; a negative one
        pays a Predator for swinging at nothing, which gives energy a source
        outside eating. Neither bound says anything about whether a *reachable*
        price is a good one -- that is what the strike-cost sweep measures.

        **These are degeneracy-boundary guards and nothing more, which is the
        honest statement of what they do.** Milestone 3b's version of this docstring
        claimed the last one prevents healing outpacing a lone attacker "so no
        single predator could ever kill", and that overclaimed:
        ``MetabolismConfig(strike_damage=5.0, health_regen=4.0,
        health_regen_delay=0)`` is **accepted** here -- net progress is 1.0 health
        per strike cycle, which is positive -- and leaves a Prey at 79.6 health
        after a full 200 step episode of uninterrupted striking. What is refused is
        net progress of zero or less. Whether the surviving margin empties
        ``MAX_HEALTH`` inside an episode is not checked, so the error message states
        the strike cycles the configured net needs.

        The episode-aware alternative was considered and rejected: ``max_cycles``
        belongs to the arena, not to a set of metabolic rates, and enforcing it here
        would refuse the legitimately short arenas the truncation tests build
        (``max_cycles=1`` and ``5``) for having nothing to do with predation.

        Raises:
            ValueError: The rates make resting survivable, disarm strikes, price a
                swing out of every Predator's reach or pay for one, or leave a
                sustained lone attacker no net progress at all.
        """
        rest_net = self.base_drain - self.rest_regen
        if rest_net < 0.0 or (rest_net == 0.0 and self.base_drain > 0.0):
            raise ValueError(
                "rest_regen must be strictly less than base_drain, so that "
                "resting slows starvation and never prevents it: got "
                f"rest_regen={self.rest_regen}, base_drain={self.base_drain} "
                f"(net {rest_net}/s while resting)"
            )
        if self.strike_damage <= 0.0:
            raise ValueError(
                "strike_damage must be positive, or a landed strike removes no "
                f"health and nothing can die of predation: got {self.strike_damage}"
            )
        if self.strike_energy_cost < 0.0:
            raise ValueError(
                "strike_energy_cost must not be negative, or swinging at nothing "
                "feeds the Predator that does it and energy has a source outside "
                f"eating: got {self.strike_energy_cost}"
            )
        if self.strike_energy_cost >= MAX_ENERGY:
            raise ValueError(
                "strike_energy_cost must be below MAX_ENERGY "
                f"({MAX_ENERGY}), or no Predator can afford a swing even on a "
                "full stomach, nothing dies of predation, and the arms race is "
                f"silently a starvation study: got {self.strike_energy_cost}"
            )
        if not 0.0 < self.wounded_speed_floor <= 1.0:
            raise ValueError(
                "wounded_speed_floor must lie in (0, 1]: it is the fraction of "
                "speed and thrust authority left at zero health, and 0 would "
                f"immobilise an agent the instant it was touched: got "
                f"{self.wounded_speed_floor}"
            )
        if self.health_regen < 0.0:
            raise ValueError(
                "health_regen must not be negative; that is a second starvation "
                f"channel, not regeneration: got {self.health_regen}"
            )
        if self.health_regen_delay < 0:
            raise ValueError(
                "health_regen_delay must not be negative: got "
                f"{self.health_regen_delay}"
            )
        cycle = STRIKE_COOLDOWN_STEPS
        regenerating = max(cycle - self.health_regen_delay, 0)
        healed = self.health_regen * regenerating / DECISION_HZ
        if healed >= self.strike_damage:
            raise ValueError(
                "health regeneration matches or outpaces a sustained lone "
                "attacker, so a single predator makes no net progress at all: a "
                f"strike lands every {cycle} decision steps, {regenerating} of "
                f"which regenerate {healed} health against "
                f"strike_damage={self.strike_damage}. Lower health_regen "
                f"({self.health_regen}/s) or raise health_regen_delay "
                f"({self.health_regen_delay})."
            )


# --- The units of MetabolismConfig, enumerated ------------------------------
#
# Every field of :class:`MetabolismConfig`, partitioned by the UNIT it is measured
# in. Four tuples rather than one comment, because Stage C scales a config by a
# factor and **a rate that is not in the first tuple is silently a second
# variable**: the arm would then differ from its comparator in the scaling AND in
# whatever the missed rate controls, and no table would say so.
#
# The partition is asserted against ``fields(MetabolismConfig)`` by
# ``test_every_metabolic_field_is_classified_by_its_unit``, so a field added to the
# dataclass without being classified here fails the suite instead of quietly
# defaulting into "not a rate". That is the whole point of writing it out: the
# Stage C order's table of rates to scale omitted ``health_regen``, which is per
# second, and an enumeration is what catches that where a transcribed list does not.
PER_SECOND_RATES: tuple[str, ...] = (
    "base_drain",
    "rest_regen",
    "move_drain",
    "sprint_drain",
    "starvation_health_drain",
    # Per second, and easy to miss because it is health rather than energy and sits
    # among the damage fields. At the shipped rates one strike takes 65.0 / 3.0 =
    # 21.7 s to undo against a 20 s episode, so "a wound outlasts the episode" is a
    # relation between this rate and the episode length -- leaving it unscaled while
    # the episode doubles reverses it.
    "health_regen",
)
# Energy or health moved by one EVENT, not by the passage of time. Unchanged by a
# clock rescaling: the same kill feeds the same 70 energy however long the episode is.
PER_EVENT_QUANTITIES: tuple[str, ...] = (
    "capture_energy",
    "graze_energy",
    "strike_damage",
    "strike_energy_cost",
)
# Counts of DECISION STEPS. These are the reason an energy-matched lengthening can
# fit more generations into an episode at all: reproduction and food supply are
# step-clocked while metabolism is second-clocked, so stretching the second stretches
# survival and leaves these where they are.
STEP_COUNTS: tuple[str, ...] = ("food_respawn_steps", "health_regen_delay")
# Dimensionless fractions of another quantity. Nothing to scale.
UNITLESS_FRACTIONS: tuple[str, ...] = (
    "exhaustion_threshold",
    "exhausted_thrust_scale",
    "exhausted_turn_scale",
    "wounded_speed_floor",
)


def starvation_time(metabolism: MetabolismConfig) -> float:
    """Return ``t_starve`` in simulated seconds: full energy to death, resting.

    The anchor quantity for every biological-time figure this project reports.
    Resting is the slowest possible death -- :meth:`MetabolismConfig.__post_init__`
    refuses any rates under which it is not a death at all -- so this is the maximum
    survivable fast, which is what starvation resistance means biologically. Two
    phases:

    * energy falls at ``base_drain - rest_regen`` until it hits zero;
    * health then falls at ``starvation_health_drain`` until the agent dies.

    A biological year is ``365.25 d / t_real`` starvation-times, and that ratio is
    scale-free: no arena units and no tick rate enter it. Computed from a config
    rather than quoted, because every figure this project reports in biological time
    has to move when the config does.

    Args:
        metabolism: The rates to read. Any config the arena accepts.

    Returns:
        Simulated seconds. ``inf`` is unreachable -- ``__post_init__`` refuses a
        non-positive resting drain -- and a zero ``starvation_health_drain`` is not,
        so the health phase is guarded rather than assumed.
    """
    resting_net = metabolism.base_drain - metabolism.rest_regen
    if resting_net <= 0.0:
        return float("inf")
    energy_phase = MAX_ENERGY / resting_net
    if metabolism.starvation_health_drain <= 0.0:
        return float("inf")
    return energy_phase + MAX_HEALTH / metabolism.starvation_health_drain


def scale_metabolism(metabolism: MetabolismConfig, factor: float) -> MetabolismConfig:
    """Return ``metabolism`` with every per-simulated-second rate divided by ``factor``.

    **Uniform** scaling, which is the only version that is exactly clock-neutral:
    :func:`starvation_time` and an episode of a fixed number of decision steps stretch
    by the identical factor, so the fraction of a biological year an episode covers
    does not move. Scaling ``base_drain`` alone -- the formula the Milestone 4 time
    sweep used -- stretches the starvation clock *faster* than the episode and makes
    that fraction fall; both are true of different scalings and neither buys
    biological time.

    Every name in :data:`PER_SECOND_RATES` is scaled and nothing else is, which is
    what makes the arm one variable away from its comparator rather than two.

    Args:
        metabolism: The rates to scale.
        factor: The divisor, ``f``. Greater than zero; ``1.0`` is the identity.

    Returns:
        A new :class:`MetabolismConfig`. It is validated by ``__post_init__`` like any
        other, so a factor that made resting survivable would be refused there.

    Raises:
        ValueError: ``factor`` is not positive.
    """
    if factor <= 0.0:
        raise ValueError(f"factor must be positive: got {factor}")
    return replace(
        metabolism,
        **{name: getattr(metabolism, name) / factor for name in PER_SECOND_RATES},
    )


# --- Carcass sharing --------------------------------------------------------


@dataclass(frozen=True)
class CarcassConfig:
    """How a kill is shared out among the Predators that worked on it.

    Milestone 7, and it exists because the accounting was wrong about carcasses
    rather than because a new mechanic was wanted. Four wolves on an elk do not each
    get a quarter of a meal: the carcass is large enough to feed all of them, which
    is the entire reason cooperative hunting pays in nature. This project divided one
    capture's worth of reward -- and one carcass's worth of energy -- between
    contributors in proportion to damage dealt, which made a pack kill exactly
    neutral: a kill takes two strikes at a ``STRIKE_COOLDOWN_STEPS`` = 10 step
    cooldown, so two Predators on one Prey kill about twice as fast as one alone, and
    half a capture in half the time is the same rate as a whole capture in full time.
    Eight mechanisms failed to produce packing against that arithmetic.

    **Both defaults are the pre-Milestone-7 arena**, exactly as
    :class:`~src.envs.observation.TraitConfig`'s are the pre-Milestone-5 one: the
    damage-weighted split, and no carcass energy beyond a contributor's damage share.
    Every run in ``runs/`` was trained under it, so a run that records no ``carcass``
    block is completely described by these values --
    ``src.visualization.run_loader.resolve_carcass_config`` relies on that and
    ``test_the_absent_carcass_block_is_the_pre_milestone_7_arena`` pins it.

    The two fields are independent on purpose, because reward and food are separate
    questions. Reward is what the policy
    optimizes; energy is what keeps the Predator alive, and a carcass has finite
    mass. Turning one on without the other is what makes ``m7_carcass_lean`` a
    one-variable comparison against ``m7_carcass``.
    """

    # Whether every Predator that holds standing damage against a dead Prey receives
    # the **full** ``CAPTURE_REWARD`` rather than a damage-weighted share of it. A
    # Predator that dealt no damage still receives nothing at either setting, which
    # is what keeps scavenging a teammate's work from being a strategy.
    #
    # False is the committed default and a control rather than neglect, in the same
    # spirit as ``PACK_PROXIMITY_COEF`` = 0.0 and ``strike_energy_cost`` = 0.0: the
    # shipped arena stays the one every earlier figure was measured in until the
    # Milestone 7 arms are ruled on. Flipping it inverts the arithmetic above -- two
    # Predators on one Prey each earn a whole capture in half the time, which is
    # twice the rate of splitting up -- and changes nothing else. ``captures``, the
    # integer metric, stays one per dead Prey either way; see
    # :meth:`ApexMatrixEnv._apply_damage`.
    undivided_capture_credit: bool = False
    # How much of ``capture_energy`` a contributor is fed **beyond** its damage
    # share. Each contributor banks
    # ``capture_energy * (damage_share + carcass_share * (1 - damage_share))``, so:
    #
    # * 0.0 -- the committed default, and the pre-Milestone-7 arithmetic exactly:
    #   one carcass feeds one carcass's worth, divided by work.
    # * 1.0 -- every contributor is fed a whole carcass, so one shared kill feeds the
    #   whole pack. This is the biologically motivated setting and the one
    #   ``m7_carcass`` runs at.
    #
    # A **lone** killer holds the whole damage share and therefore banks exactly
    # ``capture_energy`` at every setting. That is deliberate and it is what makes
    # this field safe to move: 93-98% of kills in this arena are one Predator alone,
    # so a field that scaled every kill would move Predator viability -- break-even
    # is 1.29 kills against a per-capita Prey supply of 2 -- and the arm would
    # measure starvation rather than carcass sharing.
    carcass_share: float = 0.0

    def __post_init__(self) -> None:
        """Reject a carcass share outside ``[0, 1]``.

        A degeneracy boundary and nothing more, in the same spirit as
        :meth:`MetabolismConfig.__post_init__`. Below zero, contributing damage would
        *cost* a Predator energy and eating would have a negative branch; above one,
        a contributor banks more than a whole carcass, which gives energy a source
        larger than the animal that was killed. Whether a reachable share is a good
        one is what ``m7_carcass`` and ``m7_carcass_lean`` measure.

        Raises:
            ValueError: ``carcass_share`` lies outside ``[0, 1]``.
        """
        if not 0.0 <= self.carcass_share <= 1.0:
            raise ValueError(
                "carcass_share must lie in [0, 1]: it is the fraction of "
                "capture_energy a contributor is fed beyond its damage share, so a "
                "negative value charges a Predator for eating and a value above one "
                "feeds it more than the whole carcass it killed: got "
                f"{self.carcass_share}"
            )


@dataclass
class ReproductionCounters:
    """Episode totals for the mating, gestation and birth machinery.

    Reset by every :meth:`ApexMatrixEnv.reset` and accumulated by
    :meth:`ApexMatrixEnv._resolve_reproduction`. It exists because M9.6 asks the
    milestone to distinguish two indistinguishable-looking outcomes: **births at zero
    because the reward does not move behaviour** is a finding, and **births at zero
    because the mating predicate can never be true** is a bug. The refusal breakdown
    below is the evidence that separates them, so it is accumulated in the arena rather
    than inferred afterwards from a birth count.

    An **attempt** is a living female with at least one living male of her own team
    inside ``mating_range`` on this step -- not a trigger pull, because mating is a
    predicate and Milestone 9 adds no action channel. Every attempt lands in exactly one
    of ``matings`` or the four ``refused_*`` fields, which
    ``test_every_mating_attempt_is_classified_exactly_once`` asserts rather than trusts.

    ``ready_without_partner`` is counted over a different denominator on purpose: it is
    a female who satisfies every predicate she controls and has nobody in range, so she
    is not an attempt at all. Reported beside the others as the "no partner in range"
    cause.
    """

    attempts: int = 0
    matings: int = 0
    refused_pregnant: int = 0
    refused_energy: int = 0
    refused_cooldown: int = 0
    # Her nearest eligible male was claimed by a lower-row female on the same step.
    # Contention is resolved the way grazing's is -- by ascending row index, with no
    # second choice -- so this is the count of females who lost that draw.
    refused_taken: int = 0
    ready_without_partner: int = 0
    births: int = 0
    # Gestation completed with no dormant roster row left to activate. The roster does
    # not grow, so the birth fails, the mother stays pregnant and keeps paying
    # ``pregnant_speed_scale``, and she retries on the next step. A population pressing
    # its own cap is a result, so it is counted here rather than discarded.
    failed_births: int = 0
    # --- Stage C: generation depth ------------------------------------------
    # Births keyed by the CHILD's generation, per team: ``{PREY: {1: 3, 2: 1}}`` is
    # three children of the starting roster and one grandchild. It exists because
    # ``newborn_survivors`` cannot express the claim Stage C's Q1 makes. That column
    # counts agents alive at the end that were born during the episode -- generation 1
    # surviving -- and is identical whether the population replaced itself or merely
    # produced a few babies that lived. **A generation-2 birth is the difference**: an
    # agent born during this episode became a parent during the same episode, which is
    # the only thing "sustains across generations" can mean inside one episode.
    #
    # Keyed by team because the two teams sustain or fail to sustain separately, and
    # the arena-wide sum of a Predator collapse and a Prey recovery describes neither.
    #
    # **Empty rather than zero-filled per team**, and that is load-bearing rather than
    # tidy: ``test_a_refusal_is_attributed_to_the_one_predicate_that_binds`` reads every
    # field of this dataclass and asserts that only the one counter under test is
    # truthy, so a pre-populated ``{PREDATOR: {}, PREY: {}}`` would register as a
    # counter that moved on every refusal case. An absent team is a team nothing was
    # born into, which is what the emptiness says.
    births_by_generation: dict[str, dict[int, int]] = field(default_factory=dict)


# --- Rendering --------------------------------------------------------------
WINDOW_PX = 720
# The HUD gets its own strip below the arena rather than being painted over it.
# Overlaying it hid whatever was in the top-left corner, and the counts are meant
# to be the ground truth the viewer checks its own reading of the arena against.
#
# Raised from 150 to make room for the biological-time line, and the
# arithmetic is done here rather than discovered afterwards: four large lines run
# to HUD_LINE_TOP_PX + 4 * HUD_LINE_STEP_PX = 112px, so LEGEND_TOP_PX moved from 92
# to 114 and the legend's three small lines then end at 114 + 3 * 17 = 165. A fourth
# large line into the old 150px strip would have started at y = 86 and been painted
# over by the legend at 92.
HUD_PX = 172
DEBUG_SECONDS = 10.0
# Prey are drawn at their true collision radius; Predators are deliberately
# oversized by this factor. Scale reads faster than hue, Predators are the small
# population and the ones under study, and their drawn body is therefore NOT
# their collision radius. Strike geometry is shown by the arc overlay, which is
# to scale.
PREDATOR_DRAW_SCALE = 1.8
FOOD_MARKER_PX = 6
TRAIL_DOT_PX = 2
BAR_WIDTH_PX = 22
BAR_HEIGHT_PX = 3
COLOR_BACKGROUND = (18, 20, 24)
COLOR_PANEL = (8, 9, 12)
COLOR_OBSTACLE = (90, 94, 104)
COLOR_FOOD = (86, 190, 120)
COLOR_PREDATOR = (214, 78, 68)
COLOR_PREY = (86, 148, 214)
COLOR_HUD = (222, 226, 232)
COLOR_HUD_DIM = (140, 146, 156)
COLOR_LABEL = (245, 247, 250)
COLOR_LABEL_BG = (0, 0, 0)
COLOR_SELECTED = (250, 250, 250)
COLOR_ARC = (128, 74, 68)
COLOR_STRIKE_HIT = (255, 236, 130)
COLOR_STRIKE_MISS = (110, 118, 130)
COLOR_TARGET_PREDATOR = (128, 58, 52)
COLOR_TARGET_PREY = (52, 88, 132)
COLOR_BAR_BG = (44, 48, 56)
COLOR_STAMINA = (120, 190, 230)
COLOR_ENERGY = (230, 190, 90)
COLOR_COOLDOWN = (232, 108, 98)
# --- Silhouettes, rings and the obstacle's two radii ------------------------
# Body outlines as ``(angle offset from the heading in radians, fraction of the
# drawn radius)`` per vertex, rotated by ``world.orientations`` at draw time.
#
# **Two shapes, and the pair has to survive having its colour taken away.** The
# Predator is a four-point dart with a notched tail: one vertex on the heading at
# the full radius, two swept-back shoulders, and a reflex vertex at 0.30 behind.
# The Prey is a regular pentagon with its apex on the heading. What separates them
# in a greyscale frame is not size -- ``PREDATOR_DRAW_SCALE`` already does that, and
# a viewer cannot judge absolute size without a reference -- but **how much of its
# own circle each body fills**: the dart covers 0.196 of it and the pentagon 0.757,
# a ratio that is the same at any scale. ``test_the_two_teams_are_separable_without
# _colour`` measures that off the rendered pixels rather than off these tuples.
#
# Every fraction is at or below 1.0, so the circumscribed radius of a rotated body
# is exactly the radius passed to ``clamp_drawn_centre`` -- no rotation can push a
# vertex outside a disc that fits, which is what keeps a body on a wall countable
# now that it is a polygon. ``test_a_rotated_silhouette_never_leaves_the_disc_that
# _was_clamped`` asserts it over a full turn rather than trusting the arithmetic
# here.
PREDATOR_SILHOUETTE: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (2.60, 0.92),
    (math.pi, 0.30),
    (-2.60, 0.92),
)
PREY_SILHOUETTE: tuple[tuple[float, float], ...] = tuple(
    (2.0 * math.pi * corner / 5.0, 1.0) for corner in range(5)
)
# The health ring sits just outside the body and the pregnancy ring outside that,
# so neither hides the silhouette and the selection ring clears both.
RING_GAP_PX = 4
RING_WIDTH_PX = 3
# Both rings start at the top of the body and sweep, so a partly-filled one is read
# the way a dial is. ``pygame.draw.arc`` takes radians counter-clockwise from east.
HALF_PI = 0.5 * math.pi
PREGNANCY_RING_GAP_PX = 9
PREGNANCY_RING_WIDTH_PX = 3
SELECTION_RING_GAP_PX = 13
# Width of the exhaustion tick drawn across the stamina bar, and how far it stands
# proud of the bar top and bottom so it is visible against a full bar.
TICK_WIDTH_PX = 1
TICK_OVERHANG_PX = 2
# Rows in the tallest bar stack: stamina, energy and -- Predators only -- strike
# cooldown. Named rather than left as the ``3`` in an arithmetic expression, because
# it is the term that decides how far above a body ``_draw_bars`` reaches, and a
# fourth reading added without moving it would put the stack back off the frame.
MAX_BAR_READINGS = 3
# How far above the drawn radius the bar stack reaches, from _draw_bars' own layout:
# ``len(readings) * (BAR_HEIGHT_PX + 2)`` of bars, a 4px gap under them, and the
# exhaustion tick standing TICK_OVERHANG_PX proud of the top bar.
BAR_STACK_PX = MAX_BAR_READINGS * (BAR_HEIGHT_PX + 2) + 4 + TICK_OVERHANG_PX
# How far past the drawn radius the OUTERMOST mark on a body reaches, plus one pixel
# of clear air. This is what ``_draw_agents`` clamps for, and it is the answer to
# **three separate instances of one defect**, found one round apart:
#
# * **The rings.** The polygon went through ``clamp_drawn_centre`` with ``radius``
#   while the rings were drawn at ``radius + 4``, ``+ 9`` and ``+ 13`` outside it.
#   Measured on a pregnant, wounded prey at drawn radius 5, the health ring fell from
#   87px to 21px and the gestation arc from 144px to 19px between the arena centre and
#   the bottom-left corner: **the gestation indicator was 87% invisible for a female
#   in a corner.**
# * **The label**, found by the sweep written for the above: ``label_origin`` was
#   still being handed the bare ``radius``, so an opaque label sat on the rings and,
#   because it flips inboard at the right wall, covered a different part of them at
#   different positions.
# * **The bar stack, which is not a ring, which is how two rounds of ring work walked
#   past it.** ``_draw_bars`` reaches ``BAR_STACK_PX`` = 21px above the body; the
#   clamp guaranteed 14. Measured on a predator with overlays on, one living agent:
#   stamina 63px and exhaustion tick 7px at the arena centre, **stamina 0px and tick
#   0px at the top wall.** Not degraded, gone.
#
# Nothing clips loudly here: pygame clips silently and ``_draw_hud`` repaints the
# panel over whatever crossed the bottom edge. So the constant is a ``max()`` over
# every drawn extent rather than a literal, and each term is itself derived, so a mark
# added further out cannot escape it by nobody remembering this line. The +1 is what
# lets ``_assert_frame_edge_is_clear`` be an absolute rather than a tolerance.
BODY_OUTER_GAP_PX = (
    max(
        RING_GAP_PX,
        PREGNANCY_RING_GAP_PX,
        SELECTION_RING_GAP_PX,
        BAR_STACK_PX,
    )
    + 1
)
# An obstacle stops a beam at ``obstacle_radii`` (collect_occluders) but stops a
# BODY at ``obstacle_radii + AGENT_RADIUS`` (_apply_obstacle_collisions). Two
# different radii for two different mechanisms, and the render draws both: a filled
# opaque core out to the sight radius, a bright rim on it -- the surface a ray
# terminates on -- and a dim outline at the collision radius. Static, three
# primitives per obstacle; no shadow volume is computed per frame.
COLOR_OBSTACLE_CORE = (46, 49, 56)
COLOR_OBSTACLE_REACH = (60, 63, 71)
COLOR_HEALTH = (150, 214, 150)
# The missing arc of the health ring, so a wound is a bright gap in the ring rather
# than a shorter bar nobody is looking at. `wounded_speed_floor` gives a wound a
# tactical consequence, so it has to be legible at a glance.
COLOR_WOUND = (236, 96, 84)
COLOR_PREGNANT = (226, 150, 214)
COLOR_PREGNANT_DIM = (108, 72, 102)
COLOR_EXHAUSTION_TICK = (255, 255, 255)
# The calendar anchor named on the HUD's biological-time line, and it IS named on
# screen. The wolf 14 d and hare 4 d figures are ethological **inputs** rather than
# findings, so the anchor is stated beside every calendar claim; starvation-times is
# the anchor-free primary unit and days is secondary. A HUD reading "12.4 d" with no
# anchor is an unsourced number, which is the defect class this project has spent the
# most effort correcting.
BIO_ANCHOR_NAME = "wolf"
BIO_ANCHOR_DAYS = 14.0
# Straight segments approximating the strike wedge's outer edge.
ARC_SEGMENTS = 10
# Overlay name per number key, in the order the on-screen legend lists them.
OVERLAY_ORDER: tuple[str, ...] = ("arcs", "rays", "targeting", "bars", "trails")
# An instrument nobody can operate without reading the source is not an
# instrument, so the controls are on screen.
KEY_LEGEND = (
    "SPACE pause  . step  [ ] slower/faster  TAB select  1-5 overlays  "
    "R reset  ESC quit"
)
# Left margin every HUD line is blitted at, and therefore the width a line has
# to render inside. Every line in _hud_lines and _legend_lines is asserted
# against HUD_TEXT_PX in the tests, in the font it is actually drawn with.
HUD_MARGIN_PX = 10
HUD_TEXT_PX = WINDOW_PX - HUD_MARGIN_PX
# Baseline of the first large HUD line, and the spacing between them.
HUD_LINE_TOP_PX = 8
HUD_LINE_STEP_PX = 26
# Baseline of the first small HUD line, and the spacing between them.
LEGEND_TOP_PX = 114
LEGEND_STEP_PX = 17
# Marker left behind when a HUD line had to be shortened, so a cut-off run name
# can never be read as the whole one.
LABEL_ELLIPSIS = "..."
# Sensor beams take the colour of whatever they resolved, so "what can it see"
# is readable without cross-referencing the observation vector.
RAY_COLORS = {
    int(EntityType.EMPTY): (54, 58, 66),
    int(EntityType.OBSTACLE): (128, 132, 142),
    int(EntityType.PREDATOR): (214, 78, 68),
    int(EntityType.PREY): (86, 148, 214),
    int(EntityType.FOOD): (86, 190, 120),
}


def short_id(agent_id: str) -> str:
    """Return the label drawn beside an agent, e.g. ``predator_3`` -> ``p3``.

    Predators take ``p`` and Prey take ``y`` -- not ``p`` for Prey, which would
    collide, and not the full name, which does not fit beside a body at this
    scale. Counting the population off the screen is the whole point of the
    label, so the prefix has to be unambiguous.
    """
    team, _, index = agent_id.rpartition("_")
    return f"{'p' if team == PREDATOR else 'y'}{index}"


def fit_text(text: str, font: Any, max_px: int) -> str:
    """Return ``text`` shortened from the right until it renders inside ``max_px``.

    Only the provenance label needs this: its length is set by a run directory
    name, so it cannot be bounded where it is written. The label is built with
    its ``pred:``/``prey:``/mode statement first (see
    ``scripts.watch._policy_label``) precisely so that what gets dropped here is
    the run path -- which stdout prints in full -- and never the statement of
    whether what is on screen is trained.

    Whatever is dropped is replaced by :data:`LABEL_ELLIPSIS`. Silence is the
    defect this exists to remove: appended to a large-font counts line, the
    published ``--stochastic`` label overran the window by 514px and rendered
    ``prey:TRAINED`` as ``prey:TRAINE``, which is not a shortened word but a
    different claim.
    """
    if font.size(text)[0] <= max_px:
        return text
    kept = text
    while kept and font.size(kept + LABEL_ELLIPSIS)[0] > max_px:
        kept = kept[:-1]
    return kept + LABEL_ELLIPSIS


def clamp_drawn_centre(centre: tuple[int, int], radius: int) -> tuple[int, int]:
    """Nudge a drawn body inward so a full disc is visible against an arena wall.

    The arena maps onto ``[0, WINDOW_PX]`` in both axes, so an agent within
    ``radius`` pixels of a wall has part of its body outside the frame -- and on
    the bottom wall the part outside is then painted over by the HUD panel, which
    is filled after the agents. Measured over one trained episode, 17.0% of 1655
    draw events were clipped by an edge, and predators sit in the 3 m wall band
    42.3% of the time. A half-drawn body is a body the viewer does not count, and
    miscounting the population off the screen is what this exists to prevent.

    The cost is that a body against a wall is drawn up to ``radius`` pixels
    inboard of where it is. Trails, targeting lines and strike arcs are all drawn
    from true positions, so the true position stays on screen; a countable disc is
    worth more than that pixel of positional fidelity.

    **The caller passes more than the body radius, and the cost figure above moves
    with it.** ``_draw_agents`` clamps for
    ``radius + BODY_OUTER_GAP_PX``, one pixel clear of the outermost thing drawn on a
    body, because the polygon went through this function and the rings, the label and
    the bar stack did not -- leaving a female's gestation arc **87% clipped in a
    corner** and a predator's stamina bar and exhaustion tick **entirely absent at the
    top wall**, in both cases while the body itself was drawn whole.

    **The number has moved twice and this is where it is recorded.** It was first set
    to 14px, one clear of the selection ring; the bar stack was then found to reach
    21px, so the gap is now **22px**. A wall-hugging body is displaced by
    up to ``radius + 22`` rather than ``radius``: **27px for a Prey at the default
    scale and 31px for a Predator**, against a 720px arena, or 4.3% of the frame.
    **The trade is the same one and it is made the same way** -- a mark that carries
    state is worth more than those pixels of positional fidelity, and trails,
    targeting lines and strike arcs are still drawn from true positions, so the true
    position is on screen for anyone who wants to read one. It is not a free change
    and the number is written here so the next reader can weigh it rather than
    discover it.
    """
    limit = WINDOW_PX - radius
    return (
        min(max(centre[0], radius), limit),
        min(max(centre[1], radius), limit),
    )


def silhouette_points(
    centre: tuple[int, int], radius: int, orientation: float, is_predator: bool
) -> list[tuple[float, float]]:
    """Return the polygon of one agent's body, rotated to its heading.

    **Screen y is inverted relative to world y**, so the vertical term is
    ``centre[1] - sin(...)`` -- the same convention the nose line and the strike-arc
    wedge already use. Getting it wrong makes every animal face the mirror image of
    its heading, which still looks plausible frame by frame and is invisible in a
    still: a Prey fleeing a Predator would be drawn running at it.

    Args:
        centre: Drawn body centre in pixels, already through
            :func:`clamp_drawn_centre`.
        radius: The drawn radius, which is the circumscribed radius of the returned
            polygon -- every fraction in the silhouette tables is at or below 1.0,
            so the body cannot leave the disc the centre was clamped for.
        orientation: The agent's heading in radians, ``world.orientations[row]``.
        is_predator: Which silhouette table to use.

    Returns:
        Vertices in draw order, as floats; ``pygame.draw.polygon`` rounds them.
    """
    shape = PREDATOR_SILHOUETTE if is_predator else PREY_SILHOUETTE
    return [
        (
            centre[0] + math.cos(orientation + offset) * radius * fraction,
            centre[1] - math.sin(orientation + offset) * radius * fraction,
        )
        for offset, fraction in shape
    ]


def label_origin(
    centre: tuple[int, int], radius: int, size: tuple[int, int]
) -> tuple[int, int]:
    """Return the top-left corner of an agent's label, kept inside the arena.

    The label sits to the right of the body, and flips to the left of it against
    the right wall rather than running off the frame: 10.6% of the same 1655 draw
    events had a label overrunning the right edge. An unreadable label is an
    uncountable agent.
    """
    width, height = size
    x = centre[0] + radius + 2
    if x + width > WINDOW_PX:
        x = centre[0] - radius - 2 - width
    return (
        min(max(x, 0), WINDOW_PX - width),
        min(max(centre[1] - height // 2, 0), WINDOW_PX - height),
    )


class ApexMatrixEnv(ParallelEnv):
    """Continuous-control Predator/Prey arena with a PettingZoo parallel API."""

    metadata: ClassVar[dict[str, Any]] = {
        "name": "apex_matrix_v0",
        "render_modes": ["human", "rgb_array"],
        "render_fps": int(DECISION_HZ),
        "is_parallelizable": True,
    }

    def __init__(
        self,
        num_predators: int = 4,
        num_prey: int = 8,
        num_obstacles: int = 6,
        num_food: int = 12,
        max_cycles: int = 1000,
        arena_size: float = ARENA_SIZE,
        render_mode: str | None = None,
        metabolism: MetabolismConfig | None = None,
        traits: TraitConfig | None = None,
        carcass: CarcassConfig | None = None,
        identity: IdentityConfig | None = None,
        reproduction: ReproductionConfig | None = None,
    ) -> None:
        """Configure populations, episode length, metabolism, traits and rendering.

        Args:
            num_predators: Predator population size.
            num_prey: Prey population size.
            num_obstacles: Circular cover nodes blocking movement and sight.
            num_food: Consumable nodes available to Prey.
            max_cycles: Decision steps before the episode truncates.
            arena_size: Side length of the square arena in metres.
            render_mode: ``"human"``, ``"rgb_array"`` or ``None``.
            metabolism: Energy, starvation and exhaustion rates; the shipped
                :class:`MetabolismConfig` defaults when omitted.
            traits: Per-team speed ceilings and the freeze-to-hide rule; the shipped
                :class:`TraitConfig` defaults when omitted, which is one shared
                ceiling and no hiding -- the arena as it stood before Milestone 5.
            carcass: How a kill is shared among the Predators that worked on it; the
                shipped :class:`CarcassConfig` defaults when omitted, which is the
                damage-weighted split -- the arena as it stood before Milestone 7.
            identity: Whether each agent reads a one-hot of its own slot within its
                team; the shipped :class:`IdentityConfig` defaults when omitted, which
                is visible. Unlike the three blocks above it, the default is **not**
                the pre-milestone arena: there is no setting of this block that
                reproduces a 136-wide observation, which is why every pre-Milestone-8
                checkpoint is refused rather than replayed.
            reproduction: Sex, mating, gestation and birth; the shipped
                :class:`~src.envs.observation.ReproductionConfig` defaults when omitted,
                which is the pre-Milestone-9 arena -- no sex, no dormant roster rows,
                and nothing that can be born. Note that ``num_predators`` and
                ``num_prey`` stay the **live** populations at ``reset``; the roster each
                of them is drawn from is that count plus the block's extra-slot count,
                and it is the roster that fixes ``state_space``, ``possible_agents`` and
                every buffer width.

        Raises:
            ValueError: ``render_mode`` is unsupported, or a team is larger than
                ``IDENTITY_DIM`` while the identity channel is visible -- the latter
                raised by :class:`WorldState` at the first ``reset``.
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")

        self.num_predators = num_predators
        self.num_prey = num_prey
        self.num_obstacles = num_obstacles
        self.num_food = num_food
        self.max_cycles = max_cycles
        self.arena_size = float(arena_size)
        self.render_mode = render_mode
        self.metabolism = metabolism or MetabolismConfig()
        self.traits = traits or TraitConfig()
        self.carcass = carcass or CarcassConfig()
        self.identity = identity or IdentityConfig()
        self.reproduction = reproduction or ReproductionConfig()

        # The ROSTER, which is the live population plus the dormant rows reproduction
        # asked for, and it is what everything downstream is sized from: the observation
        # geometry, ``state_space``, ``possible_agents`` and both rollout buffers. The
        # live population is what ``reset`` brings up; the rest start dormant and are
        # activated one at a time by a birth.
        #
        # The extra counts default to 0, so a roster with no reproduction block is the
        # pre-Milestone-9 roster row for row and index for index -- which is what lets
        # every figure measured in the default arena still be measured in it.
        #
        # Live rows are the LOW slots of each team's block and dormant rows the high
        # ones. That is deliberate rather than arbitrary: ``WorldState.team_slot`` and
        # the identity one-hot are indexed off exactly this ordering, so at ``reset``
        # the living population holds slots 0..n-1 and a newborn takes the lowest free
        # slot above them.
        self.roster_predators = num_predators + self.reproduction.extra_predator_slots
        self.roster_prey = num_prey + self.reproduction.extra_prey_slots

        self.possible_agents: list[str] = [
            f"{PREDATOR}_{index}" for index in range(self.roster_predators)
        ] + [f"{PREY}_{index}" for index in range(self.roster_prey)]
        self._teams: list[str] = [PREDATOR] * self.roster_predators + [PREY] * (
            self.roster_prey
        )
        self.agents: list[str] = []

        observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )
        self.observation_spaces = {
            agent: observation_space for agent in self.possible_agents
        }
        self.action_spaces = {agent: action_space for agent in self.possible_agents}
        # Centralized critic view. Sized from possible_agents, never from the
        # living subset, so the width is constant for the whole episode.
        self.state_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(global_state_dim(len(self.possible_agents)),),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng()
        self._world: WorldState | None = None
        # (centre_x, centre_y, obstacle_radius + AGENT_RADIUS) per obstacle.
        self._obstacle_geometry: list[tuple[float, float, float]] = []
        self._obstacle_centres: NDArray[np.float32] = np.zeros((0, 2), dtype=np.float32)
        self._obstacle_min_sq: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._screen: Any = None
        self._clock: Any = None
        self._font: Any = None
        self._hud_font: Any = None
        self._legend_font: Any = None
        # Optional view state supplied by ``scripts.watch``; see :meth:`render`.
        # ``None`` means the plain arena, which is what the debug window and the
        # ``rgb_array`` path draw. The renderer only ever reads it.
        self.render_overlays: Any = None
        # Episode totals for the reproduction machinery, rebuilt by every reset.
        self.reproduction_counters = ReproductionCounters()

    def observation_space(self, agent: str) -> spaces.Box:
        """Return the 155-element observation space for ``agent``."""
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        """Return the 4-channel continuous action space for ``agent``."""
        return self.action_spaces[agent]

    @property
    def world(self) -> WorldState:
        """Return the live world state, raising if ``reset`` has not been called."""
        if self._world is None:
            raise RuntimeError("reset() must be called before accessing world state")
        return self._world

    def state(self) -> NDArray[np.float32]:
        """Return the centralized state for a MAPPO critic.

        This is PettingZoo's standard ``ParallelEnv`` hook for centralized
        training with decentralized execution. Nine floats per agent over the
        full roster plus the 8 global signals, so the width matches
        ``state_space`` regardless of how many agents are alive -- or, as of
        Milestone 9, of how many have been born.
        """
        return build_global_state(self.world)

    # --- Episode lifecycle --------------------------------------------------

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict[str, Any]]]:
        """Respawn the arena and return the first observations and infos."""
        del options  # No reset options are defined for Milestone 1.
        self.reproduction_counters = ReproductionCounters()
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        alive = self._initial_alive()
        self.agents = [
            agent_id
            for agent_id, live in zip(self.possible_agents, alive)
            if bool(live)
        ]
        obstacle_positions, obstacle_radii = self._spawn_obstacles()
        positions, orientations = self._spawn_agents(
            obstacle_positions, obstacle_radii, alive
        )
        food_positions = self._spawn_food(obstacle_positions, obstacle_radii)
        # Drawn AFTER the layout, and that ordering is load-bearing rather than tidy:
        # every spawn above consumes ``self._rng``, so drawing sexes first would shift
        # the obstacle, agent and food positions of every seed and the default arena
        # would no longer reproduce the layouts every earlier figure was measured on.
        # With reproduction disabled no draw is taken at all.
        sex = self._spawn_sexes(alive)

        self._world = WorldState(
            agent_ids=self.possible_agents,
            teams=self._teams,
            obstacle_positions=obstacle_positions,
            obstacle_radii=obstacle_radii,
            food_positions=food_positions,
            food_active=np.ones(len(food_positions), dtype=bool),
            positions=positions,
            orientations=orientations,
            step=0,
            max_steps=self.max_cycles,
            time_of_day=0.0,
            arena_size=self.arena_size,
            traits=self.traits,
            identity=self.identity,
            reproduction=self.reproduction,
            alive=alive,
            sex=sex,
        )
        self._obstacle_geometry = [
            (float(centre[0]), float(centre[1]), float(radius) + AGENT_RADIUS)
            for centre, radius in zip(obstacle_positions, obstacle_radii)
        ]
        self._obstacle_centres = np.asarray(obstacle_positions, dtype=np.float32)
        self._obstacle_min_sq = (
            np.asarray(obstacle_radii, dtype=np.float32) + AGENT_RADIUS
        ) ** 2
        infos: dict[str, dict[str, Any]] = {agent: {} for agent in self.agents}
        return self._observations(), infos

    def step(self, actions: dict[str, NDArray[np.float32]]) -> tuple[
        dict[str, NDArray[np.float32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Advance one decision step (``FRAME_SKIP`` physics ticks).

        Args:
            actions: Action per live agent, each of shape ``(4,)``.

        Returns:
            ``(observations, rewards, terminations, truncations, infos)``. The last four
            are keyed by the agents that were alive at the start of the step;
            ``observations`` additionally carries any agent **born** on this step, which
            has no reward, termination or info because it did not act.
        """
        if not self.agents:
            return {}, {}, {}, {}, {}

        world = self.world
        commanded, acting = self._marshal_actions(actions)
        events = {agent_id: RewardEvents() for agent_id in self.agents}
        # Starvation is the only thing inside the physics loop that can kill, and
        # strikes resolve after it, so whoever stops being alive across the loop
        # starved. That ordering is what keeps the two causes of death separable
        # without a second death-cause array.
        alive_before = world.alive.copy()

        for _ in range(FRAME_SKIP):
            self._integrate(commanded, acting)
        self._mark_starvation(alive_before, events)
        self._advance_timers()
        self._advance_food_respawn()
        self._resolve_triggers(commanded, acting, events)
        # After the triggers, so nothing that died this step gives birth, becomes a
        # parent, or is conceived by a corpse.
        newborns = self._resolve_reproduction(events)

        world.step += 1
        world.time_of_day = (world.step % DAY_LENGTH_STEPS) / DAY_LENGTH_STEPS

        truncated = world.step >= world.max_steps
        if truncated:
            self._pay_out_stored_energy(events)

        rewards = compute_rewards(world, events)
        alive = world.alive
        index = world.agent_index
        terminations = {
            agent_id: not bool(alive[index[agent_id]]) for agent_id in self.agents
        }
        truncations = {
            agent_id: truncated and not terminations[agent_id]
            for agent_id in self.agents
        }
        infos: dict[str, dict[str, Any]] = {
            agent_id: {
                # Kills finished, one per dead prey, credited to whoever dealt the
                # most damage. What is *paid* is ``capture_credit``; see
                # :class:`~src.envs.rewards.RewardEvents`.
                "captures": events[agent_id].captures,
                "capture_credit": events[agent_id].capture_credit,
                # Effective damage landed this step. A strike that wounds without
                # killing shows up here and nowhere else, which is what lets a
                # landed strike be told from a missed one now that landing one no
                # longer implies a kill.
                "damage_dealt": events[agent_id].damage_dealt,
                "grazed": events[agent_id].grazed,
                "evaded_strike": events[agent_id].evaded_strike,
                # Death cause, split at the source. A run in which Prey mostly
                # starve and a run in which Prey are mostly eaten are completely
                # different outcomes and must never arrive as one death count.
                "starved": events[agent_id].starved,
                "captured": events[agent_id].captured,
                # Milestone 9. ``births`` is one per newborn and lands on the mother
                # only, so a team's total equals the agents that joined it;
                # ``offspring_credit`` is what was PAID, to both parents, and is zero
                # for the whole of Stage A. ``mated`` and ``birth_failed`` are the two
                # readings that separate "the mechanism did not fire" from "the
                # mechanism fired and produced nothing".
                "births": events[agent_id].births,
                "offspring_credit": events[agent_id].offspring_credit,
                "mated": events[agent_id].mated,
                "birth_failed": events[agent_id].birth_failed,
                "final_energy": events[agent_id].final_energy,
            }
            for agent_id in self.agents
        }
        # A newborn does not act on the step it was born on: it has no entry in
        # ``events``, so it is in none of the four dicts above, and it collects no
        # reward for a step it was not alive for. It is given an observation, because
        # it will be asked for an action on the next step and every consumer of this
        # method reads ``observations[agent_id]`` for the agents ``self.agents`` holds
        # afterwards. The returned observation dict is therefore a superset of the other
        # four, which it already was -- an agent that died this step is in all five.
        #
        # On the truncation step it is not even that: the episode is over, nothing will
        # be asked for an action, and appending it to ``self.agents`` would run the
        # arena past ``max_cycles``. It is still ALIVE, so it still counts in the
        # end-of-episode population, which is the quantity M9.5 defines thriving as.
        joining = [] if truncated else newborns
        observations = self._observations(joining)

        if self.render_mode == "human":
            self.render()

        self.agents = [
            agent_id
            for agent_id in self.agents
            if not (terminations[agent_id] or truncations[agent_id])
        ] + joining
        return observations, rewards, terminations, truncations, infos

    def _marshal_actions(
        self, actions: dict[str, NDArray[np.float32]]
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Pack the action dict into an ``(n, 4)`` array once per decision step.

        Returns:
            ``(commanded, acting)`` where ``commanded`` is clipped into
            ``[-1, 1]`` and indexed by world row, and ``acting`` marks the rows
            that were actually supplied an action. A row with no action holds
            zeros and ``acting`` is ``False``, so it neither moves nor triggers.
        """
        world = self.world
        commanded = np.zeros((len(world.agent_ids), ACTION_DIM), dtype=np.float32)
        acting = np.zeros(len(world.agent_ids), dtype=bool)

        supplied = [agent_id for agent_id in self.agents if agent_id in actions]
        if supplied:
            rows = np.fromiter(
                (world.agent_index[agent_id] for agent_id in supplied),
                dtype=np.int64,
                count=len(supplied),
            )
            stacked = np.asarray(
                [actions[agent_id] for agent_id in supplied], dtype=np.float32
            ).reshape(len(supplied), ACTION_DIM)
            np.clip(stacked, -1.0, 1.0, out=stacked)
            commanded[rows] = stacked
            acting[rows] = True
        return commanded, acting

    def _mark_starvation(
        self, alive_before: NDArray[np.bool_], events: dict[str, RewardEvents]
    ) -> None:
        """Record every agent that ran its energy and then its health to zero.

        Called between the physics loop and trigger resolution, where the only
        deaths that can have happened are starvations. See :meth:`step`.
        """
        world = self.world
        for row in np.flatnonzero(alive_before & ~world.alive):
            agent_id = world.agent_ids[row]
            if agent_id in events:
                events[agent_id].starved = True

    def _pay_out_stored_energy(self, events: dict[str, RewardEvents]) -> None:
        """Record every survivor's remaining energy on the truncation step.

        Called once per episode, and only for agents still alive: anything that
        died pays its death penalty and nothing else. Priced by
        :data:`~src.envs.rewards.SURVIVAL_ENERGY_COEF`, which exists so that
        surviving with a full belly beats surviving on empty -- without it there is
        no reason to eat past bare survival, and reproduction would arrive to answer
        a question that had never actually been asked.

        The loop runs once in an episode over at most the roster, not per step.
        """
        world = self.world
        for agent_id, agent_events in events.items():
            row = world.agent_index[agent_id]
            if bool(world.alive[row]):
                agent_events.final_energy = float(world.energy[row])

    def _advance_food_respawn(self) -> None:
        """Count consumed food nodes down and bring them back somewhere new.

        A node returns ``food_respawn_steps`` decision steps after it was eaten,
        at a freshly sampled obstacle-free position rather than its old one, so a
        Prey cannot memorise a fixed larder and the layout keeps changing within
        an episode.

        The Python loop covers only the nodes that came back on *this* step --
        normally none, occasionally one -- and calls the same rejection sampler
        spawning uses, because "sample until clear of every obstacle" has no
        whole-array form. It is not a per-agent loop in the step path.
        """
        world = self.world
        dormant = ~world.food_active
        if not dormant.any():
            return
        world.food_timer[dormant] -= 1
        ready = dormant & (world.food_timer <= 0)
        for node in np.flatnonzero(ready):
            world.food_positions[node] = self._free_position(
                world.obstacle_positions, world.obstacle_radii, FOOD_CLEARANCE
            )
        world.food_active[ready] = True

    # --- Spawning -----------------------------------------------------------

    def _spawn_obstacles(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return random obstacle centres and radii inside the arena margins."""
        radii = self._rng.uniform(4.0, 10.0, size=self.num_obstacles)
        margin = radii + 2.0
        positions = np.stack(
            [
                self._rng.uniform(margin, self.arena_size - margin),
                self._rng.uniform(margin, self.arena_size - margin),
            ],
            axis=1,
        )
        return positions.astype(np.float32), radii.astype(np.float32)

    def _free_position(
        self,
        obstacle_positions: NDArray[np.float32],
        obstacle_radii: NDArray[np.float32],
        clearance: float,
    ) -> NDArray[np.float32]:
        """Sample a position clear of every obstacle by ``clearance`` metres.

        Falls back to the last sample after a bounded number of attempts so
        spawning can never block on a densely packed arena.
        """
        margin = clearance + 1.0
        candidate = np.zeros(2, dtype=np.float32)
        for _ in range(64):
            candidate = self._rng.uniform(
                margin, self.arena_size - margin, size=2
            ).astype(np.float32)
            if not len(obstacle_radii):
                break
            gaps = np.linalg.norm(obstacle_positions - candidate, axis=1)
            if np.all(gaps > obstacle_radii + clearance):
                break
        return candidate

    def _initial_alive(self) -> NDArray[np.bool_]:
        """Return which roster rows hold a living agent at ``reset``.

        The low ``num_predators`` rows of the Predator block and the low ``num_prey``
        rows of the Prey block; everything above them is a dormant slot a birth can
        activate. With no extra slots configured this is every row, which is the
        pre-Milestone-9 arena.
        """
        alive = np.zeros(len(self.possible_agents), dtype=bool)
        alive[: self.num_predators] = True
        alive[self.roster_predators : self.roster_predators + self.num_prey] = True
        return alive

    def _spawn_sexes(self, alive: NDArray[np.bool_]) -> NDArray[np.float32]:
        """Return each roster row's sex, drawn per living agent from ``female_ratio``.

        :data:`~src.envs.observation.SEX_NONE` for every row in an arena with
        reproduction switched off, and for every dormant row in one that has it on: a
        slot nothing has been born into has no sex to report, and a birth assigns one
        from the same ratio.

        **No draw is taken at all while reproduction is disabled**, so the default
        arena's random stream -- and therefore every seeded layout in this project -- is
        untouched by this method existing.
        """
        sex = np.full(len(self.possible_agents), SEX_NONE, dtype=np.float32)
        if not self.reproduction.enabled:
            return sex
        rows = np.flatnonzero(alive)
        draws = self._rng.random(rows.size)
        sex[rows] = np.where(
            draws < self.reproduction.female_ratio, SEX_FEMALE, SEX_MALE
        )
        return sex

    def _spawn_agents(
        self,
        obstacle_positions: NDArray[np.float32],
        obstacle_radii: NDArray[np.float32],
        alive: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return spawn positions and facings for the living rows of the roster.

        Sampling stays a per-agent loop: it runs once per episode, it has to
        reject positions that land inside an obstacle, and the draw order fixes
        the seeded layout that ``test_reset_is_deterministic_given_a_seed``
        pins.

        **A dormant row is not sampled for**, and that is what keeps a reproduction arm
        on the same held-out layouts as every arm before it: the draws this loop takes
        are the draws the pre-Milestone-9 arena took, in the same order, so a wider
        roster does not shift the food nodes that are sampled after it. A dormant row
        keeps the origin and a zero facing until a birth puts it at its mother's
        position, and until then nothing reads either -- it is not alive.
        """
        count = len(self.possible_agents)
        positions = np.zeros((count, 2), dtype=np.float32)
        orientations = np.zeros(count, dtype=np.float32)
        for row in np.flatnonzero(alive):
            positions[row] = self._free_position(
                obstacle_positions, obstacle_radii, AGENT_RADIUS
            )
            orientations[row] = self._rng.uniform(0.0, TWO_PI)
        return positions, orientations

    def _spawn_food(
        self,
        obstacle_positions: NDArray[np.float32],
        obstacle_radii: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Scatter food nodes clear of obstacles."""
        if self.num_food == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.stack(
            [
                self._free_position(obstacle_positions, obstacle_radii, FOOD_CLEARANCE)
                for _ in range(self.num_food)
            ]
        ).astype(np.float32)

    def _observations(
        self, joining: Sequence[str] = ()
    ) -> dict[str, NDArray[np.float32]]:
        """Build observations for every live agent in one vectorized pass.

        Args:
            joining: Agents born on this step, which are not in ``self.agents`` yet but
                will be asked for an action on the next one. Empty everywhere except
                :meth:`step`.
        """
        return build_observations(self.world, list(self.agents) + list(joining))

    # --- Physics ------------------------------------------------------------

    def _integrate(
        self, commanded: NDArray[np.float32], acting: NDArray[np.bool_]
    ) -> None:
        """Advance one 30 Hz physics tick for the whole population at once.

        Every agent is advanced by the same sequence of whole-array operations
        the scalar loop used to apply one at a time: steer, thrust along the new
        heading, damp, cap, translate, clamp to the arena, resolve obstacles,
        then metabolise. ``active`` gates every write, so an agent that is dead
        or was supplied no action is left exactly as it was -- it does not
        coast, drag or regenerate.

        Args:
            commanded: ``(n, 4)`` clipped actions indexed by world row.
            acting: ``(n,)`` mask of rows that were supplied an action.
        """
        world = self.world
        active = acting & world.alive
        if not active.any():
            return

        gate = active[:, None]
        thrust_authority, turn_authority = self._exhaustion_authority()
        wound = self._wound_authority()
        # Milestone 9. Exactly 1.0 for everyone while nobody is pregnant, so the two
        # multiplications below are bit-for-bit no-ops in the pre-Milestone-9 arena.
        carrying = self._pregnancy_authority()
        thrust = commanded[:, 0] * thrust_authority * wound * carrying
        steering = commanded[:, 1] * turn_authority
        sprinting = (
            active & (commanded[:, 2] > TRIGGER_THRESHOLD) & (world.stamina > 0.0)
        )

        np.copyto(
            world.orientations,
            (world.orientations + steering * (TURN_RATE * DT)) % TWO_PI,
            where=active,
        )

        boost = thrust * (THRUST_ACCEL * DT)
        velocities = world.velocities
        heading_x = np.cos(world.orientations)
        heading_y = np.sin(world.orientations)
        velocity_x = (velocities[:, 0] + heading_x * boost) * LINEAR_DAMPING
        velocity_y = (velocities[:, 1] + heading_y * boost) * LINEAR_DAMPING

        # The cap is per agent: sprinters keep the higher ceiling, everyone else
        # is pulled back to cruise. np.where, not a branch. Both ceilings are then
        # scaled by the wound factor, which is what makes a damaged animal
        # catchable rather than merely lower on a number.
        #
        # Milestone 5: both ceilings are row-indexed arrays rather than module
        # constants, so the two teams can run at different speeds. At the default
        # traits every row holds MAX_SPEED and this is the retired arithmetic exactly.
        cap = (
            np.where(sprinting, world.sprint_speed, world.max_speed) * wound * carrying
        )
        speed = np.hypot(velocity_x, velocity_y)
        scale = np.where(speed > cap, cap / np.maximum(speed, 1e-12), 1.0)
        velocity_x *= scale
        velocity_y *= scale
        np.minimum(speed, cap, out=speed)

        np.copyto(velocities, np.stack([velocity_x, velocity_y], axis=1), where=gate)
        np.copyto(world.positions, world.positions + velocities * DT, where=gate)

        self._apply_arena_bounds(gate)
        self._apply_obstacle_collisions(active)
        self._update_physiology(active, sprinting, speed)

    def _exhaustion_authority(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return per-agent thrust and turn authority for the current stamina.

        Full authority at or above ``exhaustion_threshold`` of
        :data:`~src.envs.observation.MAX_STAMINA`, falling linearly to
        ``exhausted_thrust_scale`` and ``exhausted_turn_scale`` at zero stamina.

        This is what gives stamina teeth. Before it, running stamina to zero cost
        an agent only the sprint ceiling, which is why a Predator could spend
        42.3% of its steps accelerating into a wall for free: the drain is
        computed from *commanded* speed, before collision response, so the wall
        was already being paid for -- there was just nothing the payment bought.
        No bespoke wall-stalling penalty exists, deliberately.
        """
        metabolism = self.metabolism
        threshold = max(metabolism.exhaustion_threshold, 1e-6) * MAX_STAMINA
        reserve = np.clip(self.world.stamina / threshold, 0.0, 1.0)
        thrust_floor = metabolism.exhausted_thrust_scale
        turn_floor = metabolism.exhausted_turn_scale
        return (
            thrust_floor + (1.0 - thrust_floor) * reserve,
            turn_floor + (1.0 - turn_floor) * reserve,
        )

    def _wound_authority(self) -> NDArray[np.float32]:
        """Return the per-agent speed and thrust multiplier for current health.

        ``wounded_speed_floor`` at zero health, rising linearly to 1.0 at full
        health, so an untouched agent pays nothing and the whole term is invisible
        until something lands. Applied to the speed cap **and** to thrust
        authority, and deliberately **not** to turn authority: a wounded animal
        should be slower, not clumsier, and taking its steering away would remove
        the evasion the regeneration path is meant to reward.

        This is what gives damage a tactical consequence. Without it the first
        strike is worth only its own arithmetic; with it, the first strike makes the
        second one easier, which is the difference a pack has to discover. It rides
        on top of the stamina ramp rather than replacing it -- the two multiply --
        because they are different failures: exhaustion is spent effort and a wound
        is spent health.

        Health also falls from starvation, so a starving agent slows as well. That
        is a real consequence of one shared health pool and is left symmetric
        rather than gated on team.
        """
        floor = self.metabolism.wounded_speed_floor
        ratio = np.clip(self.world.health / MAX_HEALTH, 0.0, 1.0)
        return floor + (1.0 - floor) * ratio

    def _pregnancy_authority(self) -> NDArray[np.float32]:
        """Return the per-agent speed and thrust multiplier for carrying an offspring.

        ``pregnant_speed_scale`` on a pregnant female and exactly 1.0 on everyone else.
        This is the fitness tradeoff Milestone 9 is built around: reproducing has to
        cost survival odds, so a carrying female is slower and therefore easier prey.

        Applied to the speed cap **and** to thrust authority, in the same place and the
        same way :meth:`_wound_authority` is, and the thrust half is what makes it bite.
        Milestone 5 established that the ceiling is not this arena's speed control --
        thrust against drag converges at :data:`DRAG_LIMITED_SPEED` = 16.0 m/s and only
        0.28% of live Prey agent-steps reach the 12.0 cruise ceiling at all -- so a
        pregnancy that scaled the ceiling alone would be very nearly inert, which is
        exactly the mistake that made the sprint trait buy nothing. Scaling thrust
        scales the drag-limited terminal speed by the same factor and the acceleration
        at every speed under it.

        Deliberately **not** applied to turn authority, for the reason the wound ramp is
        not: a heavily pregnant animal is slower, not clumsier, and taking her steering
        away would remove the evasion this cost is supposed to make harder rather than
        impossible.

        With nobody pregnant every entry is exactly 1.0 and multiplying by it is a
        bit-for-bit no-op on every float it touches, so the pre-Milestone-9 arena is
        reproduced exactly rather than to within rounding.
        """
        return np.where(
            self.world.pregnant, self.reproduction.pregnant_speed_scale, 1.0
        ).astype(np.float32)

    def _apply_arena_bounds(self, gate: NDArray[np.bool_]) -> None:
        """Clamp agents inside the arena and kill the offending velocity axis.

        Both axes are handled independently, as the scalar version did: an agent
        driven into a corner loses both components, one driven into a wall keeps
        the component running along it.
        """
        world = self.world
        low, high = AGENT_RADIUS, self.arena_size - AGENT_RADIUS
        positions = world.positions
        below = gate & (positions < low)
        above = gate & (positions > high)
        np.copyto(positions, low, where=below)
        np.copyto(positions, high, where=above)
        world.velocities[below | above] = 0.0

    def _apply_obstacle_collisions(self, active: NDArray[np.bool_]) -> None:
        """Push penetrating agents out of each obstacle, obstacle by obstacle.

        The loop runs over the obstacle axis, not the agent axis. There are a
        handful of obstacles and up to a hundred agents, so iterating the small
        fixed axis and broadcasting over the population keeps the sequential
        per-obstacle push-out semantics -- an agent squeezed out of one obstacle
        is re-tested against the next from its corrected position -- while
        removing the per-agent Python cost, which is where the expense was.
        """
        world = self.world
        positions = world.positions
        velocities = world.velocities

        # Screen the whole obstacle set in one broadcast first. Nobody is
        # touching an obstacle on most ticks, and in that case the sequential
        # loop below would do nothing at all, so skipping it wholesale is exact
        # rather than approximate. Once anything is penetrating, every obstacle
        # is walked in order, because pushing an agent off one can push it into
        # the next.
        if not self._obstacle_min_sq.size:
            return
        offsets = positions[None, :, :] - self._obstacle_centres[:, None, :]
        distance_sq = np.einsum("knd,knd->kn", offsets, offsets)
        if not ((distance_sq < self._obstacle_min_sq[:, None]) & active[None, :]).any():
            return

        for centre_x, centre_y, minimum in self._obstacle_geometry:
            offset_x = positions[:, 0] - centre_x
            offset_y = positions[:, 1] - centre_y
            distance_sq = offset_x * offset_x + offset_y * offset_y
            penetrating = active & (distance_sq < minimum * minimum)
            if not penetrating.any():
                continue

            distance = np.sqrt(distance_sq)
            resolved = distance > 1e-6
            normal_x = np.where(resolved, offset_x / np.maximum(distance, 1e-6), 1.0)
            normal_y = np.where(resolved, offset_y / np.maximum(distance, 1e-6), 0.0)
            np.copyto(positions[:, 0], centre_x + normal_x * minimum, where=penetrating)
            np.copyto(positions[:, 1], centre_y + normal_y * minimum, where=penetrating)

            inward = velocities[:, 0] * normal_x + velocities[:, 1] * normal_y
            sliding = penetrating & (inward < 0.0)
            np.copyto(
                velocities[:, 0], velocities[:, 0] - normal_x * inward, where=sliding
            )
            np.copyto(
                velocities[:, 1], velocities[:, 1] - normal_y * inward, where=sliding
            )

    def _update_physiology(
        self,
        active: NDArray[np.bool_],
        sprinting: NDArray[np.bool_],
        speed: NDArray[np.float32],
    ) -> None:
        """Spend stamina and energy for this tick, and starve whoever is empty.

        ``speed`` is the commanded speed for this tick, after the cap but before
        any collision response, which is what expenditure should reflect: an
        agent flooring the throttle into a wall is paying for movement it does
        not get.

        Energy is symmetric across the teams -- both populations burn it -- and
        the net is always negative. A stopped agent recovers ``rest_regen``
        against a strictly larger ``base_drain``, so rest slows the decline and
        can never reverse it; effort adds ``move_drain`` and then
        ``sprint_drain`` on top. At zero energy health decays at
        ``starvation_health_drain`` until the agent eats or dies, and
        :meth:`step` reads that death back out as starvation rather than
        predation.
        """
        world = self.world
        metabolism = self.metabolism
        moving = speed > MOVING_SPEED_EPS

        stamina_drain = np.where(
            moving,
            STAMINA_DRAIN * np.where(sprinting, 2.0, 1.0) * DT,
            -STAMINA_REGEN * DT,
        )
        np.copyto(
            world.stamina,
            np.clip(world.stamina - stamina_drain, 0.0, MAX_STAMINA),
            where=active,
        )

        energy_drain = np.where(
            moving,
            metabolism.base_drain
            + metabolism.move_drain
            + np.where(sprinting, metabolism.sprint_drain, 0.0),
            metabolism.base_drain - metabolism.rest_regen,
        )
        np.copyto(
            world.energy,
            np.maximum(0.0, world.energy - energy_drain * DT),
            where=active,
        )

        # Healing, and the reason it is not optional: without it damage is a
        # ratchet. Every prey that is ever touched dies eventually regardless of
        # what it does, evasion buys nothing, and the mutual-starvation failure of
        # Milestone 3a returns wearing a different costume. Withheld while under
        # attack (``steps_since_struck``, reset to zero by every landed strike) and
        # while starving, so it can never fight the starvation drain -- the two
        # conditions are mutually exclusive on ``energy``, which is what keeps
        # health monotone for an agent that has run out.
        recovering = (
            active
            & (world.energy > 0.0)
            & (world.steps_since_struck >= metabolism.health_regen_delay)
        )
        if recovering.any():
            # The health actually restored, not the nominal rate: an agent one tick
            # below full recovers only the sliver it is missing, and the attribution
            # decay below has to be given the delta that was really applied.
            healed = np.where(
                recovering,
                np.minimum(metabolism.health_regen * DT, MAX_HEALTH - world.health),
                0.0,
            )
            world.health += healed
            self._decay_attribution(healed)

        starving = active & (world.energy <= 0.0)
        if not starving.any():
            return
        np.copyto(
            world.health,
            np.clip(
                world.health - metabolism.starvation_health_drain * DT,
                0.0,
                MAX_HEALTH,
            ),
            where=starving,
        )
        world.alive &= ~(starving & (world.health <= 0.0))

    def _decay_attribution(self, healed: NDArray[np.float32]) -> None:
        """Retire each contributor's damage in proportion to health regenerated.

        Milestone 3c. Attribution used to accumulate over a victim's whole life and
        never decay, and the measured consequence was that **18.9% of all attributed
        damage had been healed back and was still being paid for** -- so the reward
        priced a lone wound followed by 15 seconds of recovery exactly as highly as
        the same damage delivered simultaneously, which is the reverse of what the
        mechanic exists to reward. ``killers per kill`` likewise counted a Predator
        whose damage the Prey had fully recovered from.

        Every contributor's share is scaled by the same factor, so **relative shares
        are untouched** and only the absolute pool shrinks: healing does not
        redistribute credit between Predators, it removes credit from all of them
        together. That keeps ``sum(damage_dealt[:, victim])`` **at or below** the
        health the victim is actually missing -- an inequality, not an equality, and
        the clamp described below is why: starvation removes health with nobody to
        attribute it to, so the missing health can exceed the attributed pool. The
        invariant that makes the capture split mean something is the one the
        inequality already carries: no Predator is ever paid for damage the victim no
        longer carries. And it makes simultaneous damage worth strictly more
        than the same damage spread across a recovery window, which is the actual
        incentive to converge.

        Clamped at zero rather than allowed to go negative. Starvation removes health
        with nobody to attribute it to, so a Prey that starved down, ate, and then
        regenerated can legitimately heal more than any Predator ever took off it.

        Args:
            healed: Health restored this tick, indexed by world row; zero for any
                agent that did not regenerate.
        """
        world = self.world
        # Column totals for the whole roster in one contiguous reduction, then the
        # rescale applied only to the columns that both healed and carry something.
        # Slicing the attribution matrix by the regenerating rows first would copy
        # most of it every physics tick; in practice only a handful of columns hold
        # any attribution at all, and they are the only ones that need touching.
        totals = world.damage_dealt.sum(axis=0)
        rows = np.flatnonzero((healed > 0.0) & (totals > 0.0))
        if not rows.size:
            return
        standing = totals[rows]
        world.damage_dealt[:, rows] *= (
            np.maximum(standing - healed[rows], 0.0) / standing
        )

    def _advance_timers(self) -> None:
        """Tick the strike, mating and gestation clocks for the whole roster.

        Both are per decision step, and both are advanced here -- before
        :meth:`_resolve_triggers` -- so that a strike landing later in this same
        step resets ``steps_since_struck`` to zero and the victim regenerates
        nothing on the following step.
        """
        world = self.world
        np.maximum(world.cooldown - 1, 0, out=world.cooldown)
        world.steps_since_struck += 1
        # Milestone 9's two clocks, advanced here for the same reason the other two are:
        # both are per decision step, and gestation must be advanced BEFORE
        # :meth:`_resolve_reproduction` reads it, so a female conceiving on step t
        # carries for exactly ``gestation_steps`` steps and gives birth on
        # t + gestation_steps rather than one step early or late.
        np.maximum(world.mating_cooldown - 1, 0, out=world.mating_cooldown)
        world.gestation += world.pregnant

    # --- Interaction --------------------------------------------------------

    def _resolve_triggers(
        self,
        commanded: NDArray[np.float32],
        acting: NDArray[np.bool_],
        events: dict[str, RewardEvents],
    ) -> None:
        """Resolve the action-trigger channel once per decision step."""
        world = self.world
        triggered = acting & world.alive & (commanded[:, 3] > TRIGGER_THRESHOLD)
        if not triggered.any():
            return
        self._resolve_strikes(triggered & world.is_predator, events)
        self._resolve_grazing(triggered & ~world.is_predator, events)

    def _resolve_strikes(
        self, striking: NDArray[np.bool_], events: dict[str, RewardEvents]
    ) -> None:
        """Resolve every triggering Predator's strike simultaneously.

        The predator x prey distance and bearing matrices are built once for the
        whole step; each off-cooldown striker deals ``strike_damage`` to the nearest
        Prey inside its 60 degree frontal arc, and Prey die when health reaches zero.

        **The contention rule is gone, and its removal is the point.** A strike used
        to set ``health = 0``, so two Predators hitting one Prey in a step had to be
        settled by row index and the higher-index one spent its swing for nothing.
        Damage needs no such rule: both strikers land, both are credited what they
        dealt, and :meth:`_apply_damage` splits the reward between them. That is
        what makes two wolves better than one without paying either of them for
        standing near the other.

        A striker whose arc was empty missed, and pays evasion credit to every
        living Prey inside ``EVASION_RADIUS`` -- unchanged. A striker that landed
        never pays evasion credit. Liveness is read after damage resolves, so a Prey
        killed this step earns no evasion credit from someone else's miss.

        **Milestone 3d: a resolved swing costs ``strike_energy_cost`` energy**, and
        it is spent here, beside the cooldown and before any target is sought. A
        swing into empty space therefore costs exactly what a swing into a Prey
        costs, and that symmetry is the treatment: charging on the hit instead
        would pay for the behaviour the experiment exists to measure.

        A Predator holding less than the price cannot swing. The affordability test
        is the same predicate as the cooldown, so a refused pull spends no
        cooldown, seeks no target, pays no evasion credit and can be re-made on the
        next step -- the swing does not happen rather than happening on credit. One
        holding *exactly* the price swings and lands on zero energy, which starts
        it starving on the following step.

        At the shipped ``strike_energy_cost`` of 0.0 the test is ``energy >= 0.0``,
        which every row satisfies because :meth:`_update_physiology` floors energy
        at zero, so the price is exactly a no-op: the sweep's control arm is the
        pre-3d arena bit for bit, not merely within seed noise.
        """
        world = self.world
        cost = self.metabolism.strike_energy_cost
        # Both the cooldown and the price are spent on the attempt, before any
        # target is sought, so an unaffordable pull is refused rather than
        # discounted.
        rows = np.flatnonzero(striking & (world.cooldown <= 0) & (world.energy >= cost))
        if not rows.size:
            return
        world.cooldown[rows] = STRIKE_COOLDOWN_STEPS
        world.energy[rows] -= cost

        prey_rows = world.team_rows(PREY)
        if not prey_rows.size:
            return

        orientations = world.orientations[rows]
        headings = np.stack([np.cos(orientations), np.sin(orientations)], axis=1)
        offsets = (
            world.positions[prey_rows][None, :, :] - world.positions[rows][:, None, :]
        )
        distances = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
        bearings = np.einsum("pqd,pd->pq", offsets, headings) / np.maximum(
            distances, 1e-6
        )
        in_cone = (distances <= STRIKE_RANGE) & (bearings >= STRIKE_ARC_COS)
        hit = in_cone.any(axis=1)

        if hit.any():
            nearest = np.argmin(np.where(in_cone, distances, np.inf), axis=1)
            self._apply_damage(rows[hit], prey_rows[nearest[hit]], events)

        missed = ~hit
        if missed.any():
            evading = (distances[missed] <= EVASION_RADIUS).any(axis=0)
            evading &= world.alive[prey_rows]
            for prey_row in prey_rows[evading]:
                prey_id = world.agent_ids[prey_row]
                if prey_id in events:
                    events[prey_id].evaded_strike = True

    def _apply_damage(
        self,
        attackers: NDArray[np.int64],
        victims: NDArray[np.int64],
        events: dict[str, RewardEvents],
    ) -> None:
        """Land every strike of one step, kill whatever it emptied, and pay for it.

        ``attackers[i]`` struck ``victims[i]``. Attacker rows are unique -- a
        Predator resolves at most one strike per step -- but victim rows are not,
        which is the whole reason this milestone exists.

        Three things are decided here, and each is a choice rather than a detail:

        * **Overkill is shared down, not credited.** Several strikers landing on one
          Prey in the same step can raise raw damage above what the Prey had left.
          Attributing raw damage would pay for health that was not there, so each
          striker's raw damage is scaled by ``min(raw total, remaining) / raw
          total``. Attributed damage therefore tracks the health the Prey is
          **currently** missing rather than every point ever taken off it: healing
          retires attribution in proportion, in
          :meth:`_decay_attribution`. Milestone 3b claimed the lifetime sum instead,
          and with regeneration on that was wrong by the 18.9% of attributed damage
          the Prey had healed back and was still being paid for.
        * **Who contributed is decided by the damage that still stands**, and what
          each contributor is then paid is decided by :class:`CarcassConfig`. A
          Predator that dealt no damage is paid nothing and fed nothing at either
          setting, so scavenging a teammate's work is never a strategy, and a wound
          the Prey has since recovered from has been decayed away -- damage delivered
          simultaneously is worth strictly more than the same damage spread over a
          recovery window.

          At the committed default the reward is **split** by damage share: a lone
          killer takes the whole ``CAPTURE_REWARD``, two equal contributors take half
          apiece, and one dead Prey pays exactly one ``CAPTURE_REWARD`` in total. That
          was meant to make packing pay on throughput -- two half-captures in half the
          time -- and Milestone 7 is here because it does not: half of twice as fast
          is exactly neutral, and eight mechanisms failed against that arithmetic.

          Under ``undivided_capture_credit`` every contributor takes the **full**
          ``CAPTURE_REWARD``, so one dead Prey pays as many captures as it had
          contributors and two Predators on one Prey each earn a whole capture in half
          the time. Energy is a separate question with its own field, because a
          carcass has finite mass: each contributor banks
          ``capture_energy * (damage_share + carcass_share * (1 - damage_share))``,
          which is the damage-weighted split at ``carcass_share`` 0.0 and a whole
          carcass each at 1.0. A lone killer banks exactly ``capture_energy`` at every
          setting.
        * **Only living contributors count, and the damage share is renormalized over
          them.** A Predator that wounded this Prey and has since starved cannot be
          paid: its reward would land on a row that has left the episode. Its share is
          redistributed rather than dropped, so under the split rule one dead Prey
          still pays exactly one ``CAPTURE_REWARD`` in total -- the invariant the split
          is worth nothing without. The striker that emptied the Prey is alive by
          construction, so there is always at least one recipient.

        ``captures`` is bookkeeping laid alongside that: exactly one per dead Prey,
        credited to whichever living Predator dealt the most of its damage (ties to
        the lower row), so a team's capture count still equals Prey deaths by
        predation and ``captures/episode`` still means kills. Nothing is paid from it.
        """
        world = self.world
        damage = self.metabolism.strike_damage
        struck, inverse = np.unique(victims, return_inverse=True)
        raw = np.bincount(
            inverse, weights=np.full(victims.size, damage, dtype=np.float64)
        )
        remaining = world.health[struck].astype(np.float64)
        dealt = damage * (np.minimum(raw, remaining) / raw)[inverse]

        world.damage_dealt[attackers, victims] += dealt.astype(np.float32)
        world.health[struck] = np.maximum(0.0, remaining - raw).astype(np.float32)
        # Every landed strike restarts the victim's regeneration delay, which is
        # what stops healing from undoing a sustained attack.
        world.steps_since_struck[struck] = 0
        for row, amount in zip(attackers, dealt):
            events[world.agent_ids[row]].damage_dealt += float(amount)

        killed = struck[world.health[struck] <= 0.0]
        if not killed.size:
            return
        world.alive[killed] = False

        contributions = np.where(
            world.alive[:, None], world.damage_dealt[:, killed], 0.0
        )
        totals = contributions.sum(axis=0)
        if not (totals > 0.0).all():
            raise RuntimeError(
                "a prey died with no living predator holding damage against it, so "
                "its capture reward has no recipient and the split would be nan: "
                f"rows {killed[totals <= 0.0].tolist()}"
            )
        # Damage share per (predator, victim), renormalized over living
        # contributors. Prey rows and non-contributors are zero, so every array below
        # is safe to read for the whole roster at once.
        damage_share = contributions / totals
        contributed = damage_share > 0.0
        carcass = self.carcass
        # What is PAID, summed over the prey this predator helped kill this step: a
        # full capture per victim under undivided credit, its damage share otherwise.
        if carcass.undivided_capture_credit:
            credit = np.where(contributed, 1.0, 0.0)
        else:
            credit = damage_share
        credit_of = credit.sum(axis=1)
        # What is EATEN, and it is a separate quantity with its own config field. At
        # carcass_share 0.0 this is ``damage_share`` unchanged -- ``x + 0.0 * (1 - x)``
        # is exactly ``x`` in floating point, so the committed default reproduces the
        # pre-Milestone-7 arena bit for bit rather than approximately.
        energy_of = np.where(
            contributed,
            damage_share + carcass.carcass_share * (1.0 - damage_share),
            0.0,
        ).sum(axis=1)
        creditors = np.flatnonzero(contributed.any(axis=1))
        world.energy[creditors] = np.minimum(
            MAX_ENERGY,
            world.energy[creditors]
            + self.metabolism.capture_energy * energy_of[creditors],
        )
        for row in creditors:
            events[world.agent_ids[row]].capture_credit += float(credit_of[row])
        for row in np.argmax(contributions, axis=0):
            events[world.agent_ids[row]].captures += 1
        for prey_row in killed:
            prey_id = world.agent_ids[prey_row]
            if prey_id in events:
                events[prey_id].captured = True

    def _resolve_grazing(
        self, grazing: NDArray[np.bool_], events: dict[str, RewardEvents]
    ) -> None:
        """Resolve every triggering Prey's graze simultaneously.

        The prey x food matrix is built once for the whole step; each triggering
        Prey reaches for its single nearest active node, and gets it only if
        that node is inside ``CONSUME_RANGE``. Grazing is a Prey's only way back
        up, and the node it took goes dark until
        :meth:`_advance_food_respawn` brings it back elsewhere.

        Contention is resolved the same way strikes are: **two Prey consuming
        the same food node in one step are resolved by ascending agent row
        index.** The lower-index Prey gets the node and the energy; the other's
        trigger is spent with no reward and no second choice.
        """
        world = self.world
        rows = np.flatnonzero(grazing)
        if not rows.size:
            return
        nodes = np.flatnonzero(world.food_active)
        if not nodes.size:
            return

        offsets = (
            world.food_positions[nodes][None, :, :] - world.positions[rows][:, None, :]
        )
        gaps = np.sqrt(np.einsum("pfd,pfd->pf", offsets, offsets))
        closest = np.argmin(gaps, axis=1)
        within = gaps[np.arange(rows.size), closest] <= CONSUME_RANGE
        if not within.any():
            return

        claimed = closest[within]
        claimants = rows[within]
        consumed, first = np.unique(claimed, return_index=True)
        winners = claimants[first]
        world.food_active[nodes[consumed]] = False
        world.food_timer[nodes[consumed]] = self.metabolism.food_respawn_steps
        world.energy[winners] = np.minimum(
            MAX_ENERGY, world.energy[winners] + self.metabolism.graze_energy
        )
        for prey_row in winners:
            events[world.agent_ids[prey_row]].grazed = True

    # --- Reproduction -------------------------------------------------------

    def _resolve_reproduction(self, events: dict[str, RewardEvents]) -> list[str]:
        """Resolve completed gestations and then new matings, in that order.

        Called after :meth:`_resolve_triggers`, so nothing that died this step can give
        birth, become a parent or be conceived by a corpse -- liveness is read once,
        after the only two things in the step that can kill.

        Births are resolved **before** matings, and this docstring used to credit that
        ordering with preventing a silent double-count: a female who delivers spends her
        ``mating_cooldown`` at the birth, so she cannot conceive again on the same step.
        That is true of this order and it is **not** the reason for it. Under the
        opposite order she is still pregnant when the predicate is evaluated and
        ``~world.pregnant`` blocks her just as completely -- a different predicate, the
        same outcome. The swap is neutral for the concern the old wording named, which
        is why swapping these two lines left the whole suite green.

        What the ordering actually decides is when a newborn becomes a participant.
        Resolving births first makes a newborn a live member of its team's roster **on
        its own birth step**, so it is ranked as a neighbour, counted in the refusal
        breakdown, and -- if ``newborn_energy`` reaches ``mating_energy`` -- able to
        mate that step. On the committed arms it cannot: ``newborn_energy`` is 50.0
        against a ``mating_energy`` of 60.0, so the consequence is reachable only by
        configuration, and it is pinned by a test that configures it --
        ``test_a_newborn_is_a_participant_on_its_own_birth_step`` -- rather than left as
        a claim in a comment.

        Returns:
            The ids of the agents born this step, in ascending roster row order.
        """
        if not self.reproduction.enabled:
            return []
        newborns = self._resolve_births(events)
        self._resolve_matings(events)
        return newborns

    def _resolve_births(self, events: dict[str, RewardEvents]) -> list[str]:
        """Activate one dormant slot per completed gestation, and pay both parents.

        A newborn takes the **lowest free dormant row of its mother's team**, at her
        position and facing, with ``newborn_energy`` and ``newborn_health``, and a sex
        drawn from the same ``female_ratio`` a spawned agent's is. Every other field is
        set to exactly the value :class:`~src.envs.observation.WorldState` gives a
        spawned agent at ``reset``, including both axes of the damage attribution
        matrix -- which is what "a newborn is indistinguishable from a spawned agent"
        means operationally, and it is asserted rather than described.

        **When no dormant row is free the birth fails.** The roster does not grow: the
        mother stays pregnant, keeps paying ``pregnant_speed_scale``, retries on the
        next step, and the failure is counted. A population pressing its own cap is a
        finding, not an error.

        Both parents are credited a full ``OFFSPRING_REWARD`` when
        ``offspring_credit`` is set, and the mother alone is credited the ``births``
        count at every setting -- one per newborn, so a team's births equal the agents
        that joined it, exactly as ``captures`` equals the prey that left it. A sire who
        has since starved or been eaten is paid nothing, for the same reason
        :meth:`_apply_damage` pays only living contributors: his reward would land on a
        row that has left the episode.
        """
        world = self.world
        repro = self.reproduction
        counters = self.reproduction_counters
        ready = np.flatnonzero(
            world.alive & world.pregnant & (world.gestation >= repro.gestation_steps)
        )
        newborns: list[str] = []
        for mother in ready:
            mother_id = world.agent_ids[mother]
            team = PREDATOR if world.is_predator[mother] else PREY
            roster = world.team_rows(team, alive_only=False)
            free = roster[world.dormant[roster]]
            if not free.size:
                counters.failed_births += 1
                if mother_id in events:
                    events[mother_id].birth_failed = True
                continue

            child = int(free[0])
            sire = int(world.sire[mother])
            self._activate_slot(child, int(mother), sire)
            newborns.append(world.agent_ids[child])
            counters.births += 1
            # Keyed by the CHILD's generation, so the sum over the keys is the birth
            # count and a key of 2 or more is a birth to a parent who was itself born
            # during this episode. Read after ``_activate_slot`` has written the row.
            depth = int(world.generation[child])
            by_generation = counters.births_by_generation.setdefault(team, {})
            by_generation[depth] = by_generation.get(depth, 0) + 1

            world.pregnant[mother] = False
            world.gestation[mother] = 0
            world.sire[mother] = -1
            world.mating_cooldown[mother] = repro.mating_cooldown
            if mother_id in events:
                events[mother_id].births += 1
            if not repro.offspring_credit:
                continue
            for parent in (int(mother), sire):
                if parent < 0 or not bool(world.alive[parent]):
                    continue
                parent_id = world.agent_ids[parent]
                if parent_id in events:
                    events[parent_id].offspring_credit += 1.0
        return newborns

    def _activate_slot(self, child: int, mother: int, sire: int = -1) -> None:
        """Bring dormant row ``child`` up as a newborn at row ``mother``'s position.

        Every field is written, including the ones a dormant row already holds the right
        value in. That is deliberate: the guarantee this method exists to provide is
        that **a newborn is indistinguishable from a spawned agent in every path that
        touches it**, and a guarantee that depends on a dormant row never having been
        written to is one that a future edit elsewhere can quietly break. Both axes of
        ``damage_dealt`` are cleared for the same reason -- a dormant row cannot strike
        and cannot be struck, so they are already zero, and clearing them is what makes
        the invariant local instead of an inference about the rest of the arena.

        ``dormant`` is cleared and never set again, so **a slot is used at most once per
        episode.** A recycled slot would put two agents in one rollout-buffer row, and
        the backward GAE recursion would chain the second one's returns through the
        first one's transitions.

        The newborn inherits its mother's facing rather than a fresh random one, so a
        birth consumes exactly one draw from ``self._rng`` -- the sex -- and the layout
        stream stays as legible as it is at ``reset``.

        ``generation`` is the one field here that is inherited rather than reset, and it
        is the one field a newborn is therefore NOT indistinguishable from a spawned
        agent in. That is deliberate and it is safe for the invariant above, because
        nothing in the step path, the observation, the reward or the critic reads it:
        it exists to be measured, exactly as ``spawned`` does, and the tests that assert
        a newborn matches a spawned agent compare the arrays the arena actually uses.

        Args:
            child: The dormant roster row to bring up.
            mother: The row giving birth.
            sire: The row that fathered the child, ``-1`` for none recorded. Read only
                for the generation depth, and a dead sire's row still carries his --
                rows are never recycled, so his depth outlives him.
        """
        world = self.world
        repro = self.reproduction
        parent_depth = int(world.generation[mother])
        if sire >= 0:
            parent_depth = max(parent_depth, int(world.generation[sire]))
        world.generation[child] = parent_depth + 1
        world.dormant[child] = False
        world.alive[child] = True
        world.positions[child] = world.positions[mother]
        world.orientations[child] = world.orientations[mother]
        world.velocities[child] = 0.0
        world.stamina[child] = MAX_STAMINA
        world.health[child] = repro.newborn_health
        world.energy[child] = repro.newborn_energy
        world.cooldown[child] = 0
        world.steps_since_struck[child] = NEVER_STRUCK
        world.damage_dealt[child, :] = 0.0
        world.damage_dealt[:, child] = 0.0
        world.pregnant[child] = False
        world.gestation[child] = 0
        world.mating_cooldown[child] = 0
        world.sire[child] = -1
        world.sex[child] = (
            SEX_FEMALE if float(self._rng.random()) < repro.female_ratio else SEX_MALE
        )

    def _resolve_matings(self, events: dict[str, RewardEvents]) -> None:
        """Mate every eligible pair of one step, and classify every refusal.

        A pair is eligible when both are living members of the same team, one female and
        one male, within ``mating_range``, both holding at least ``mating_energy``, and
        both off their ``mating_cooldown``; the female must not already be pregnant.
        Each parent then pays ``mating_energy_cost`` and spends a fresh cooldown, and
        the female begins gestating with the male recorded as the sire.

        **Mating is a predicate on proximity, not an action**, because Milestone 9 adds
        no action channel: an agent's only lever over it is where it goes. That is the
        limitation that makes the refusal breakdown worth accumulating -- with no
        trigger to pull, "nothing reproduced" has to be separable into "no pair was ever
        eligible" and "pairs were eligible and the behaviour did not seek them out".

        Contention is resolved exactly as grazing's is: **each female takes her single
        nearest eligible male, and a male claimed by a lower-row female is gone.** She
        does not fall back to her second choice, for the same reason a Prey that loses a
        food node does not reach for another one -- the alternative is a matching
        problem with an arbitrary objective, and the arena has never solved one.
        """
        world = self.world
        repro = self.reproduction
        counters = self.reproduction_counters
        for team in (PREDATOR, PREY):
            rows = world.team_rows(team)
            females = rows[world.sex[rows] == SEX_FEMALE]
            males = rows[world.sex[rows] == SEX_MALE]
            if not females.size or not males.size:
                continue

            offsets = (
                world.positions[males][None, :, :]
                - world.positions[females][:, None, :]
            )
            gaps = np.sqrt(np.einsum("fmd,fmd->fm", offsets, offsets))
            in_range = gaps <= repro.mating_range
            fed = world.energy >= repro.mating_energy
            rested = world.mating_cooldown <= 0
            female_ready = ~world.pregnant[females] & fed[females] & rested[females]
            male_ready = fed[males] & rested[males]

            # A female with nobody in range is not an attempt; she is the "no partner in
            # range" cause, and only if she was ready to mate in the first place.
            partnered = in_range.any(axis=1)
            counters.ready_without_partner += int(
                np.count_nonzero(female_ready & ~partnered)
            )
            counters.attempts += int(np.count_nonzero(partnered))

            candidate = in_range & female_ready[:, None] & male_ready[None, :]
            nearest = np.argmin(np.where(candidate, gaps, np.inf), axis=1)
            eligible = candidate[np.arange(females.size), nearest]

            claimed: set[int] = set()
            for local in np.flatnonzero(partnered):
                female = int(females[local])
                if not eligible[local]:
                    # ``fed`` is the snapshot the eligibility above was decided from,
                    # handed down rather than re-read. See ``_count_refusal``: reading
                    # energy live inside this loop attributes a cooldown refusal to
                    # energy whenever an earlier mating on the same step charged the
                    # only male in range.
                    self._count_refusal(counters, female, males[in_range[local]], fed)
                    continue
                partner = int(nearest[local])
                if partner in claimed:
                    counters.refused_taken += 1
                    continue
                claimed.add(partner)
                self._mate(female, int(males[partner]), events)
                counters.matings += 1

    def _count_refusal(
        self,
        counters: ReproductionCounters,
        female: int,
        candidates: NDArray[np.int64],
        fed: NDArray[np.bool_],
    ) -> None:
        """Attribute one refused mating attempt to exactly one cause.

        ``candidates`` are the living males of her team inside ``mating_range``, so this
        is only ever called for an attempt. Precedence is pregnancy, then energy, then
        cooldown, and it has to be an ordering rather than a set of independent counts:
        an already-pregnant female on a fresh cooldown fails two predicates and is one
        refusal, and counting her twice would make the breakdown stop summing to the
        attempt count -- which is the one property that makes it evidence.

        Pregnancy first because it is a property of the female alone and outranks
        everything about the male. Energy before cooldown because energy is the
        predicate the *behaviour* controls: an agent that has not eaten cannot mate, and
        that is the reading M9.6 needs in order to tell "the predicate can never be
        true" from "the policy does not seek mates".

        **``fed`` is passed in rather than recomputed, and that is the whole of the
        point.** :meth:`_resolve_matings` evaluates ``energy >= mating_energy`` once,
        before the contention loop, and decides eligibility from it. It used to read
        ``world.energy`` **live**, inside that loop, after earlier matings on the same
        step had already charged their parents ``mating_energy_cost``. So a female
        refused on her own cooldown, whose only in-range male had been charged by a
        lower-row female moments earlier, was attributed to *energy* -- for a male who
        was fed at the instant her eligibility was decided. The sum invariant held
        throughout, which is why the existing test could not see it: every attempt still
        landed in exactly one bucket, just the wrong one. The attribution has to be read
        off the same snapshot the decision was.

        Cooldown is the residual and needs no array of its own: pregnancy and energy are
        the only two predicates that can bind before it in the precedence order, so an
        attempt that is neither is a cooldown by construction -- on her side or on his.
        """
        world = self.world
        if bool(world.pregnant[female]):
            counters.refused_pregnant += 1
            return
        if not bool(fed[female]) or not bool(fed[candidates].any()):
            counters.refused_energy += 1
            return
        counters.refused_cooldown += 1

    def _mate(self, female: int, male: int, events: dict[str, RewardEvents]) -> None:
        """Charge both parents, start the female's gestation, and record the sire.

        The subtraction needs no clamp: ``ReproductionConfig.__post_init__`` refuses a
        ``mating_energy_cost`` above ``mating_energy``, and both parents were tested
        against that threshold, so neither can be taken below zero energy. A clamp here
        would silently make the cost smaller than the config says for exactly the
        parents least able to afford it.

        Nothing is paid for the mating itself at any setting. What is priced is the
        birth -- an outcome the agent caused -- and never the act, which is a state it
        was in; that is the distinction between the two rewards that shaped behaviour in
        this arena and the two proximity terms that did not.
        """
        world = self.world
        repro = self.reproduction
        world.energy[female] -= repro.mating_energy_cost
        world.energy[male] -= repro.mating_energy_cost
        world.mating_cooldown[female] = repro.mating_cooldown
        world.mating_cooldown[male] = repro.mating_cooldown
        world.pregnant[female] = True
        world.gestation[female] = 0
        world.sire[female] = male
        for parent in (female, male):
            parent_id = world.agent_ids[parent]
            if parent_id in events:
                events[parent_id].mated = True

    # --- Rendering ----------------------------------------------------------

    def _ensure_display(self) -> Any:
        """Lazily initialise Pygame and return the module handle."""
        import pygame

        if self._screen is None:
            pygame.init()
            pygame.font.init()
            size = (WINDOW_PX, WINDOW_PX + HUD_PX)
            if self.render_mode == "human":
                pygame.display.init()
                pygame.display.set_caption("Apex Matrix -- debug view")
                self._screen = pygame.display.set_mode(size)
            else:
                self._screen = pygame.Surface(size)
            self._clock = pygame.time.Clock()
            self._font = pygame.font.SysFont("consolas", 14, bold=True)
            self._hud_font = pygame.font.SysFont("consolas", 21, bold=True)
            self._legend_font = pygame.font.SysFont("consolas", 13)
        return pygame

    def _to_pixels(self, position: NDArray[np.float32]) -> tuple[int, int]:
        """Convert arena metres to screen pixels with the y axis flipped."""
        scale = WINDOW_PX / self.arena_size
        return (
            int(float(position[0]) * scale),
            int(WINDOW_PX - float(position[1]) * scale),
        )

    def _overlay_enabled(self, name: str) -> bool:
        """Return whether debug overlay ``name`` is switched on.

        Always ``False`` when no view state has been attached, so the debug
        window and the ``rgb_array`` path draw the plain arena.
        """
        overlays = self.render_overlays
        return overlays is not None and bool(overlays.overlays.get(name, False))

    def render(self) -> NDArray[np.uint8] | None:
        """Draw the arena for the configured ``render_mode``.

        Obstacles, food, agents, headings and a count HUD are always drawn. The
        debug overlays are drawn only when ``self.render_overlays`` carries view
        state, which ``scripts/watch.py`` supplies; the attributes read from it
        are ``overlays`` (name -> bool), ``selected``, ``trails``, ``flashes``,
        ``fps``, ``paused``, ``captures``, ``grazes``, ``evasions``,
        ``selected_reward`` and ``policy_label``. See
        :class:`src.visualization.viewer_state.ViewerState`. Nothing here writes
        to the world or to that object.

        Returns:
            An ``(H, W, 3)`` uint8 frame in ``rgb_array`` mode, else ``None``.
        """
        if self.render_mode is None:
            return None

        pygame = self._ensure_display()
        scale = WINDOW_PX / self.arena_size
        world = self.world
        self._screen.fill(COLOR_BACKGROUND)

        self._draw_terrain(pygame, world, scale)
        if self._overlay_enabled("trails"):
            self._draw_trails(pygame, world)
        if self._overlay_enabled("targeting"):
            self._draw_targeting(pygame, world)
        if self._overlay_enabled("arcs"):
            self._draw_strike_arcs(pygame, world, scale)
        if self._overlay_enabled("rays"):
            self._draw_sensor_rays(pygame, world)
        self._draw_agents(pygame, world, scale)
        self._draw_hud(pygame, world)

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            overlays = self.render_overlays
            fps = getattr(overlays, "fps", None) or DECISION_HZ
            self._clock.tick(max(1, round(float(fps))))
            return None
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(self._screen)), axes=(1, 0, 2)
        )

    def _draw_terrain(self, pygame: Any, world: WorldState, scale: float) -> None:
        """Draw obstacles at both of their radii, and food as diamonds.

        Food gets a shape of its own rather than another shade of circle: with a
        dozen nodes on screen the only reliable way to count eight Prey is for
        nothing else to be a filled circle.

        **An obstacle has two radii and they are not the same number**, which a flat
        disc could not say. It stops a sight ray at ``obstacle_radii`` -- that is the
        radius :func:`~src.envs.observation.collect_occluders` hands the ray cast --
        and it stops a *body* at ``obstacle_radii + AGENT_RADIUS``, which is what
        :meth:`_apply_obstacle_collisions` tests against a centre. So the opaque core
        is drawn to the sight radius with a bright rim on it, being the surface a beam
        terminates on, and a dim outline marks the collision radius outside it. The
        gap between the two rings is the band an agent cannot enter but can see
        across.

        Static and three primitives per obstacle: nothing here computes a shadow
        volume, and the dynamic proof of occlusion is already the sensor-ray overlay,
        whose beams take the colour of whatever stopped them.
        """
        for centre, radius in zip(world.obstacle_positions, world.obstacle_radii):
            pixels = self._to_pixels(centre)
            sight = max(int(float(radius) * scale), 1)
            reach = max(int((float(radius) + AGENT_RADIUS) * scale), sight + 1)
            pygame.draw.circle(self._screen, COLOR_OBSTACLE_REACH, pixels, reach, 1)
            pygame.draw.circle(self._screen, COLOR_OBSTACLE_CORE, pixels, sight)
            pygame.draw.circle(self._screen, COLOR_OBSTACLE, pixels, sight, 2)
        for position, active in zip(world.food_positions, world.food_active):
            if not bool(active):
                continue
            x, y = self._to_pixels(position)
            points = [
                (x, y - FOOD_MARKER_PX),
                (x + FOOD_MARKER_PX, y),
                (x, y + FOOD_MARKER_PX),
                (x - FOOD_MARKER_PX, y),
            ]
            pygame.draw.polygon(self._screen, COLOR_FOOD, points)
            pygame.draw.polygon(self._screen, COLOR_BACKGROUND, points, 1)

    def _draw_trails(self, pygame: Any, world: WorldState) -> None:
        """Dot the last recorded positions of every agent, oldest dimmest.

        This is the overlay that separates patrolling from circling from camping
        a food node, none of which are distinguishable from a single frame.
        """
        trails = getattr(self.render_overlays, "trails", None)
        if trails is None:
            return
        for row in range(len(world.agent_ids)):
            points = trails.trail(row)
            if len(points) < 2:
                continue
            base = COLOR_PREDATOR if world.is_predator[row] else COLOR_PREY
            count = len(points)
            for index, point in enumerate(points):
                fade = 0.2 + 0.8 * (index + 1) / count
                color = tuple(int(channel * fade) for channel in base)
                pygame.draw.circle(
                    self._screen, color, self._to_pixels(point), TRAIL_DOT_PX
                )

    def _draw_targeting(self, pygame: Any, world: WorldState) -> None:
        """Join each Predator to its nearest Prey and each Prey to its nearest threat.

        Four lines converging on one Prey is pack hunting; four lines on four
        different Prey is not. That distinction is the reason this overlay exists.
        Nothing is drawn once either team is extinct.
        """
        predators = world.team_rows(PREDATOR)
        prey = world.team_rows(PREY)
        if not predators.size or not prey.size:
            return
        positions = world.positions
        offsets = positions[prey][None, :, :] - positions[predators][:, None, :]
        distances = np.einsum("pqd,pqd->pq", offsets, offsets)

        for local, row in enumerate(predators):
            target = prey[int(np.argmin(distances[local]))]
            pygame.draw.line(
                self._screen,
                COLOR_TARGET_PREDATOR,
                self._to_pixels(positions[row]),
                self._to_pixels(positions[target]),
                2,
            )
        for local, row in enumerate(prey):
            threat = predators[int(np.argmin(distances[:, local]))]
            pygame.draw.line(
                self._screen,
                COLOR_TARGET_PREY,
                self._to_pixels(positions[row]),
                self._to_pixels(positions[threat]),
                1,
            )

    def _draw_strike_arcs(self, pygame: Any, world: WorldState, scale: float) -> None:
        """Outline each Predator's strike wedge, filling it on the frame it fires.

        The wedge is ``STRIKE_RANGE`` metres deep and spans ``STRIKE_ARC_COS``
        either side of the heading, i.e. exactly the region
        :meth:`_resolve_strikes` tests, drawn to scale. A landed strike fills
        bright; a missed one thickens to grey. Watching which of the two happens
        is how "strikes deliberately" is told from "sprays the trigger".
        """
        flashes = getattr(self.render_overlays, "flashes", {}) or {}
        half_angle = math.acos(STRIKE_ARC_COS)
        reach = STRIKE_RANGE * scale
        for row in world.team_rows(PREDATOR):
            centre = self._to_pixels(world.positions[row])
            orientation = float(world.orientations[row])
            points = [centre]
            for index in range(ARC_SEGMENTS + 1):
                angle = (
                    orientation - half_angle + (2.0 * half_angle * index / ARC_SEGMENTS)
                )
                points.append(
                    (
                        centre[0] + math.cos(angle) * reach,
                        centre[1] - math.sin(angle) * reach,
                    )
                )
            flash = flashes.get(int(row))
            if flash is None:
                pygame.draw.polygon(self._screen, COLOR_ARC, points, 1)
            elif flash[0]:
                pygame.draw.polygon(self._screen, COLOR_STRIKE_HIT, points)
            else:
                pygame.draw.polygon(self._screen, COLOR_STRIKE_MISS, points, 3)

    def _draw_sensor_rays(self, pygame: Any, world: WorldState) -> None:
        """Draw the selected agent's 16 beams, coloured by what each resolved.

        The beams come from :func:`src.envs.observation.cast_rays` itself rather
        than from a redrawing of it, so what is on screen is what is in the
        observation vector. Behaviour that looks stupid is usually an agent that
        cannot see what the human watching can -- and under Milestone 5's hiding rule
        that is the literal case, so the rule is applied here too. A beam drawn
        through a frozen Prey is the whole point of the overlay: it is what the
        selected Predator actually failed to see.
        """
        selected = getattr(self.render_overlays, "selected", None)
        if selected is None:
            return
        row = world.agent_index.get(selected)
        if row is None or not bool(world.alive[row]):
            return

        occluders = collect_occluders(world)
        origin = world.positions[row]
        orientation = float(world.orientations[row])
        distances, one_hot = cast_rays(
            origin,
            orientation,
            occluders,
            occluders.agent_rows.get(selected),
            hide_beyond=(
                self.traits.flush_distance
                if self.traits.prey_freeze_hiding and bool(world.is_predator[row])
                else None
            ),
        )
        directions = beam_directions(orientation)
        start = self._to_pixels(origin)
        for beam in range(len(distances)):
            hot = one_hot[beam]
            kind = int(np.argmax(hot)) + 1 if hot.any() else int(EntityType.EMPTY)
            endpoint = origin + directions[beam] * (
                float(distances[beam]) * MAX_RAY_RANGE
            )
            pygame.draw.line(
                self._screen, RAY_COLORS[kind], start, self._to_pixels(endpoint), 1
            )

    def _draw_agents(self, pygame: Any, world: WorldState, scale: float) -> None:
        """Draw every living agent, its heading, its bars and its short id label.

        Predators are drawn oversized (:data:`PREDATOR_DRAW_SCALE`); see that
        constant for why the drawn body is not the collision radius. Every agent
        carries its label, which is what makes the population countable and what
        makes a single individual followable across a sequence of frames.

        Both the body and the label are held inside the arena --
        :func:`clamp_drawn_centre` and :func:`label_origin` -- so that an agent on
        a wall is still a whole disc with a readable label. An agent on a wall that
        cannot be counted is the miscount this guards against.

        **The filled disc is a heading-aware silhouette** built by
        :func:`silhouette_points`, one shape per team, and the radius handed to
        ``clamp_drawn_centre`` is unchanged because it is the polygon's circumscribed
        radius: a rotated body occupies exactly the disc the old circle did. The nose
        line survives it. A dart is directional at a glance and a pentagon is not
        much, so removing the line would have made heading *less* legible than it was
        before the shape carried any heading at all.

        Three physiological states are on the body itself rather than only in the
        bars, because the bars are an overlay and a wound has a tactical consequence:
        the health ring (:meth:`_draw_health_ring`) and, for a pregnant female, the
        gestation ring (:meth:`_draw_pregnancy_ring`).
        """
        selected = getattr(self.render_overlays, "selected", None)
        bars = self._overlay_enabled("bars")
        body = AGENT_RADIUS * scale
        for row, agent_id in enumerate(world.agent_ids):
            if not bool(world.alive[row]):
                continue
            is_predator = bool(world.is_predator[row])
            if is_predator:
                radius = max(int(body * PREDATOR_DRAW_SCALE), 9)
                color = COLOR_PREDATOR
            else:
                radius = max(int(body), 5)
                color = COLOR_PREY
            centre = clamp_drawn_centre(
                self._to_pixels(world.positions[row]), radius + BODY_OUTER_GAP_PX
            )
            orientation = float(world.orientations[row])
            pygame.draw.polygon(
                self._screen,
                color,
                silhouette_points(centre, radius, orientation, is_predator),
            )
            self._draw_health_ring(pygame, world, row, centre, radius)
            self._draw_pregnancy_ring(pygame, world, row, centre, radius)
            if agent_id == selected:
                pygame.draw.circle(
                    self._screen,
                    COLOR_SELECTED,
                    centre,
                    radius + SELECTION_RING_GAP_PX,
                    2,
                )

            reach = radius + 8
            nose = (
                centre[0] + int(math.cos(orientation) * reach),
                centre[1] - int(math.sin(orientation) * reach),
            )
            pygame.draw.line(self._screen, COLOR_HUD, centre, nose, 2)
            if bars:
                self._draw_bars(pygame, world, row, centre, radius)
            label = self._font.render(
                short_id(agent_id), True, COLOR_LABEL, COLOR_LABEL_BG
            )
            # Offset by the ring band, not by the body radius. The label is blitted
            # last and carries an opaque COLOR_LABEL_BG, so at radius + 2 it sat on
            # top of all three rings -- and because it FLIPS inboard against the
            # right wall it covered a different part of them at different positions.
            # Measured on the wall sweep: a prey's gestation arc read 144px in the
            # open and 96px at the right wall, purely from the label moving. Same
            # defect as the clipped rings, one layer out.
            self._screen.blit(
                label,
                label_origin(centre, radius + BODY_OUTER_GAP_PX, label.get_size()),
            )

    def _draw_health_ring(
        self,
        pygame: Any,
        world: WorldState,
        row: int,
        centre: tuple[int, int],
        radius: int,
    ) -> None:
        """Ring the body with its health, the missing arc drawn as a wound.

        ``health`` was the one physiological array :meth:`_draw_bars` never showed,
        and it is the array with the sharpest tactical consequence: below
        ``MAX_HEALTH`` an agent pays ``wounded_speed_floor`` on its speed ceiling, so
        a wounded Prey is a catchable Prey. A wound has to be visible, and a bar three
        pixels tall inside an overlay that can be switched off is not visible -- so
        this is drawn unconditionally, and the *deficit* is drawn in
        :data:`COLOR_WOUND` rather than simply left dark. A full-health animal has a
        closed ring of one colour; a wounded one has a bright gap whose size is the
        wound.

        **The accepted cost, measured rather than asserted in a comment.** Drawing
        this ungated is the single largest part of the renderer's frame cost, so the
        number is recorded beside it.

        **The harness, stated, because the first version of this table was measured on
        an empty arena.** ``render()`` alone inside the timed region, ``rgb_array``,
        n = 250 after one warm-up frame, three interleaved paired runs against the
        renderer as it stood before these marks were added and against this build with
        this method stubbed out, on one machine in one session. The arena is **stepped
        with random actions**, so bodies move and the trail buffer fills to its
        capacity of 30, and **every agent
        is held alive** at 60% of stamina, energy and health, so every ring, bar and
        tick is drawn on every frame. Identity is off, which the 48+96 roster requires.

        ================  =========  =========  ==========  =====================
        condition         before     after      delta       of which this ring
        ================  =========  =========  ==========  =====================
        4+8 plain         2.089 ms   2.255 ms   +0.166 ms   +0.066  (40%)
        4+8 overlays      2.696 ms   2.871 ms   +0.175 ms   +0.050  (29%)
        48+96 plain       2.683 ms   3.554 ms   +0.871 ms   +0.554  (64%)
        48+96 overlays    8.450 ms   9.361 ms   +0.911 ms   +0.601  (66%)
        ================  =========  =========  ==========  =====================

        The ring is drawn per living agent, so its share rises with the roster: two
        fifths of the increase at twelve agents and two thirds at 144.

        **Two earlier measurements of this disagreed with the table above, and the
        reason is the harness, so it is written down rather than left as noise.** One
        gave +0.495 / +0.536 at 48+96 -- roughly half -- because its loop stepped the
        arena with random actions and **never revived anything**: every one of the 144
        agents had starved by frame 250, so most timed frames drew no bodies at all and
        the delta it measured was the cost of rendering an empty arena. Re-measured
        with the roster held alive, the deltas land at +0.871 and +0.911, against
        +0.840 and +0.946 measured independently. An overlay baseline of 4.112 ms from
        a third measurement is also reproducible and is a **trail-depth** difference:
        with the trail buffer at depth 1 instead of its capacity of 30 this harness
        reads 4.163 ms, and with it full, 8.450 ms. So **alive count moves the delta
        and trail depth moves the overlay baseline**, and a cost table that names
        neither is not a measurement.

        **The budget is not breached** -- 9.36 ms is 107 fps at the production roster
        with every overlay on, every agent alive and the trails full, against a 10 Hz
        decision rate. An earlier report of this cost said "~5%" from the 12-agent case
        alone; a frame budget is a measurable claim, so the figure is corrected here,
        beside the code it describes.
        """
        fraction = min(max(float(world.health[row]) / MAX_HEALTH, 0.0), 1.0)
        span = radius + RING_GAP_PX
        box = (centre[0] - span, centre[1] - span, 2 * span, 2 * span)
        if fraction > 0.0:
            pygame.draw.arc(
                self._screen,
                COLOR_HEALTH,
                box,
                HALF_PI,
                HALF_PI + TWO_PI * fraction,
                RING_WIDTH_PX,
            )
        if fraction < 1.0:
            pygame.draw.arc(
                self._screen,
                COLOR_WOUND,
                box,
                HALF_PI + TWO_PI * fraction,
                HALF_PI + TWO_PI,
                RING_WIDTH_PX,
            )

    def _draw_pregnancy_ring(
        self,
        pygame: Any,
        world: WorldState,
        row: int,
        centre: tuple[int, int],
        radius: int,
    ) -> None:
        """Ring a pregnant female with her gestation clock, outside the health ring.

        ``world.pregnant`` went undrawn for the whole of Milestone 9, and a whole
        measurement was spent on it. **Two marks, because gestation is a clock and a
        clock showing only "running" is half an instrument**: a closed dim circle says
        she is carrying at all -- which a progress arc alone could not, since it is
        empty on the step of conception -- and a bright arc over it says how far along
        she is, as ``gestation`` against the run's own ``gestation_steps``.

        With it legible, ``pregnant_speed_scale`` becomes watchable in the trail
        spacing of the animal wearing the ring, which is the M9 mechanism nothing has
        yet resolved.

        Drawn for nobody in an arena with reproduction disabled, where
        ``world.pregnant`` is all-False by construction.
        """
        if not bool(world.pregnant[row]):
            return
        span = radius + PREGNANCY_RING_GAP_PX
        box = (centre[0] - span, centre[1] - span, 2 * span, 2 * span)
        pygame.draw.circle(
            self._screen, COLOR_PREGNANT_DIM, centre, span, PREGNANCY_RING_WIDTH_PX
        )
        term = max(int(self.reproduction.gestation_steps), 1)
        progress = min(max(float(world.gestation[row]) / term, 0.0), 1.0)
        if progress > 0.0:
            pygame.draw.arc(
                self._screen,
                COLOR_PREGNANT,
                box,
                HALF_PI,
                HALF_PI + TWO_PI * progress,
                PREGNANCY_RING_WIDTH_PX,
            )

    def _draw_bars(
        self,
        pygame: Any,
        world: WorldState,
        row: int,
        centre: tuple[int, int],
        radius: int,
    ) -> None:
        """Stack stamina, energy and (Predators only) strike cooldown above an agent.

        The stamina bar carries the **exhaustion threshold** as a tick, because a
        stamina reading with no threshold on it does not say whether the animal is
        about to lose thrust and steering authority -- which is the only thing
        stamina does. The tick's position is
        :meth:`exhaustion_tick_fraction` of the bar's span, read from **this run's
        own metabolism block** exactly as :meth:`_exhaustion_authority` reads it, so
        a run with a different threshold draws the tick somewhere else. It is a
        fraction of ``MAX_STAMINA`` and it is not a module constant and not 0.5.
        """
        readings = [
            (COLOR_STAMINA, float(world.stamina[row]) / MAX_STAMINA),
            (COLOR_ENERGY, float(world.energy[row]) / MAX_ENERGY),
        ]
        if bool(world.is_predator[row]):
            readings.append(
                (COLOR_COOLDOWN, float(world.cooldown[row]) / STRIKE_COOLDOWN_STEPS)
            )
        left = centre[0] - BAR_WIDTH_PX // 2
        top = centre[1] - radius - len(readings) * (BAR_HEIGHT_PX + 2) - 4
        for index, (color, fraction) in enumerate(readings):
            y = top + index * (BAR_HEIGHT_PX + 2)
            pygame.draw.rect(
                self._screen, COLOR_BAR_BG, (left, y, BAR_WIDTH_PX, BAR_HEIGHT_PX)
            )
            filled = int(BAR_WIDTH_PX * min(max(fraction, 0.0), 1.0))
            if filled:
                pygame.draw.rect(self._screen, color, (left, y, filled, BAR_HEIGHT_PX))
        pygame.draw.rect(
            self._screen,
            COLOR_EXHAUSTION_TICK,
            (
                left + self.exhaustion_tick_offset(),
                top - TICK_OVERHANG_PX,
                TICK_WIDTH_PX,
                BAR_HEIGHT_PX + 2 * TICK_OVERHANG_PX,
            ),
        )

    def exhaustion_tick_fraction(self) -> float:
        """Return where the exhaustion threshold falls along the stamina bar.

        ``self.metabolism.exhaustion_threshold * MAX_STAMINA`` is the stamina at
        which thrust and turn authority begin to fall, and the bar spans
        ``MAX_STAMINA``, so the position is that quantity over that span. Written as
        the division rather than collapsed to ``exhaustion_threshold``, because the
        threshold is a stamina value and the bar is a stamina axis; the day one of
        those stops being normalised by ``MAX_STAMINA`` the arithmetic here is the
        thing that has to change.
        """
        threshold = self.metabolism.exhaustion_threshold * MAX_STAMINA
        return min(max(threshold / MAX_STAMINA, 0.0), 1.0)

    def exhaustion_tick_offset(self) -> int:
        """Return the tick's pixel offset from the left edge of the stamina bar."""
        span = BAR_WIDTH_PX - TICK_WIDTH_PX
        return int(round(span * self.exhaustion_tick_fraction()))

    def _team_census(self, world: WorldState, team: str) -> tuple[int, int, int]:
        """Return ``(live, ever_lived, unborn)`` for one team's roster rows.

        **This method exists because the one-liner it replaced published a false
        figure.** ``_hud_lines`` reported deaths as ``rows.size - live``,
        which was exactly right for every milestone through 8, when the roster was
        fixed and every row held an animal from the first step. **Milestone 9 made
        population a state variable**: the roster is ``num_predators +
        extra_predator_slots`` from the first ``reset``, and the dormant rows a birth
        activates start with ``alive`` clear. They were being counted as corpses. At
        ``reset`` on ``runs/c1b_paid/seed0``, before a single step and with twelve
        animals visibly alive on screen, the panel read
        ``PRED 4/8 (4 dead)  PREY 8/16 (8 dead)``.

        **The quantity wanted is "has this row ever held an animal", and
        ``world.dormant`` is exactly that array.** Its own docstring: *"Rows no agent
        has EVER been born into... Cleared at a birth and never set again."* It is
        ``~alive`` at construction, so in a reproduction-disabled arena -- where every
        row is live from the start -- it is all-False and ``ever_lived`` collapses to
        the roster size, reproducing the pre-Milestone-9 line exactly.

        **``sex != SEX_NONE`` would also work, but only with a conditional, and that
        is why it is not used.** ``_spawn_sexes`` returns ``SEX_NONE`` for every row
        and takes no draw at all while reproduction is disabled, ``_activate_slot``
        writes ``world.sex[child]`` at a birth, and nothing anywhere clears ``sex`` on
        death -- so the two rules agree wherever reproduction is on, which
        ``test_the_two_ever_lived_rules_agree_where_both_are_defined`` asserts rather
        than leaving as a reading of the code. But a naive unconditional
        ``ever_lived = sex != SEX_NONE`` **silently reports zero deaths in every
        pre-Milestone-9 arena**, which is a worse defect than the one being fixed and
        passes every test that does not look for it. ``dormant`` cannot be written
        that way: it is already all-False there, as a property of the array rather
        than of a branch somebody remembered to add.

        Args:
            world: The world to count.
            team: ``PREDATOR`` or ``PREY``.

        Returns:
            ``live`` animals now, ``ever_lived`` rows that have held one, and
            ``unborn`` roster slots no birth has filled. ``ever_lived - live`` is the
            death count, and every one of the three is true of the frame it is drawn
            on.
        """
        rows = world.team_rows(team, alive_only=False)
        alive = world.alive[rows]
        ever_lived = alive | ~world.dormant[rows]
        return (
            int(np.count_nonzero(alive)),
            int(np.count_nonzero(ever_lived)),
            int(np.count_nonzero(~ever_lived)),
        )

    def _census_line(self, world: WorldState) -> str:
        """Return the step-and-population line, in the form the arena calls for.

        Two forms, keyed on ``reproduction.enabled``, which is fixed for the episode
        so the line cannot change shape mid-run:

        * **reproduction off** -- ``PRED 4/4 (0 dead)``, byte-identical to what this
          line has always printed. There are no dormant rows in that arena, so there
          is no unborn count to report and nothing to abbreviate.
        * **reproduction on** -- ``PRED 4/4 (0d 4u)``: live, ever-lived, then deaths
          and unborn slots. Both are needed, because ``PRED 5/8`` with three of those
          eight never born is a second false statement hiding inside the first.

        **The abbreviation is forced by the width budget and is glossed on screen.**
        Spelled out as ``(48 dead, 48 unborn)`` this line reaches **960px** against a
        710px panel and would push the Prey group off the right edge of every frame,
        which is the exact defect the 166px overrun taught this panel. So the letters
        carry it and :meth:`_legend_lines` says what they mean, in the arena that uses
        them.

        **The published maximum was wrong once and the parentheses went with it.**
        This docstring claimed ``PRED 48/96 (48d 48u)  PREY 96/192 (96d 96u)`` = 708px
        as the worst case. That is correct arithmetic about the
        wrong string -- it maximises the *roster* fields and leaves the others at one
        digit, when in fact **every field reaches two or three digits at once as soon
        as a reproduction arm has had both births and deaths**, which is the ordinary
        state of the arm the viewer points at. The real worst case at that roster is
        ``step 1000/1000  PRED 10/20 (10d 76u)  PREY 10/110 (100d 82u)`` --
        **720px, over by 10** -- so ``82u)`` was cut off. The parentheses are dropped
        for the four characters they cost, which brings the same worst case to
        **672px** with 38px to spare.

        **The bound, stated with its roster, because the width is unbounded in the
        roster and any fixed panel loses eventually.** Enumerated over every reachable
        ``(live, ever_lived)`` pair rather than hand-picked states:

        ==================  ==========  =======
        roster (pred/prey)  worst line  verdict
        ==================  ==========  =======
        8 / 16 (c1b_paid)   564px       fits
        96 / 192 (the widest the suite builds)  672px  fits
        300 / 600           744px       **would not fit**
        ==================  ==========  =======

        ``test_the_census_line_fits_at_every_reachable_state`` does that enumeration
        against this method rather than against a copy of its format string. No arena
        this project ships comes close: ``runs/c1b_paid`` is 8/16 rows and its worst
        line is 564px, so **no frame ever produced was wrong** -- what was wrong was
        the published maximum and a guard aimed at two states that both happened to be
        narrow.
        """
        parts = [f"step {world.step:4d}/{world.max_steps}"]
        for team, name in ((PREDATOR, "PRED"), (PREY, "PREY")):
            live, ever_lived, unborn = self._team_census(world, team)
            dead = ever_lived - live
            if self.reproduction.enabled:
                parts.append(f"{name} {live}/{ever_lived} {dead}d {unborn}u")
            else:
                parts.append(f"{name} {live}/{ever_lived} ({dead} dead)")
        return "  ".join(parts)

    def _hud_lines(self, world: WorldState) -> list[str]:
        """Return the large HUD lines, top to bottom.

        Split out of :meth:`_draw_hud` so the contents can be asserted as strings
        rather than trusted. Every line must render inside :data:`HUD_TEXT_PX`,
        which the previous single 73-character counts line did not: it overran by
        166px at the *default* 12-agent roster, so ``food 12/12`` and part of the
        Prey death count sat off the right edge of the window in every frame.

        Deaths are reported per team alongside the live count because "how many
        are left" and "how many were there" are different questions and only the
        pair answers either. The pair once answered neither -- see
        :meth:`_team_census`, which is where that line is now built. The first two
        lines are always present, because the plain debug window carries no view
        state; the selection line needs one.

        **The biological-time line is last and is always present**, because it is
        world state -- the step counter and the run's own metabolism block -- and not
        view state, so the plain debug window gets it too. It is appended rather than
        inserted so no existing line changes index. See :meth:`_biological_line`.
        """
        food = (
            f"food {int(np.count_nonzero(world.food_active))}"
            f"/{int(world.food_active.size)}"
        )
        lines = [self._census_line(world)]
        overlays = self.render_overlays
        if overlays is None:
            lines.append(food)
            lines.append(self._biological_line(world))
            return lines
        lines.append(
            f"{food}  captures {overlays.captures:2d}  "
            f"grazes {overlays.grazes:2d}  evasions {overlays.evasions:3d}"
        )
        selected = overlays.selected
        lines.append(
            f"sel {short_id(selected) if selected else '--':>3s}  "
            f"reward {overlays.selected_reward:+7.3f}  "
            f"{overlays.fps:.0f} fps{'  PAUSED' if overlays.paused else ''}"
        )
        lines.append(self._biological_line(world))
        return lines

    def _biological_line(self, world: WorldState) -> str:
        """Return the elapsed biological time, in starvation-times and in days.

        ``world.step / DECISION_HZ`` is the elapsed simulated seconds and
        :func:`starvation_time` turns **this run's own metabolism block** into
        ``t_starve``; the quotient is the anchor-free unit.
        The function is called rather than re-derived here, and 18.718 s is not
        hard-coded anywhere in the renderer -- a scaled Stage C arm has a different
        ``t_starve`` and has to print a different number.

        **The anchor is named on screen**, which is the whole reason the line is
        formatted here rather than assembled inline. The wolf 14 d and hare 4 d
        figures are ethological **inputs** rather than findings, so they must be
        stated beside every calendar claim; a HUD reading ``15.0 d`` with nothing
        beside it is an unsourced number. Starvation-times leads because it is
        scale-free: a biological year is simply how many starvation-times fit into
        ``365.25 d / t_real``, which needs no arena units and no tick rate.

        ``t_starve`` is ``inf`` where ``starvation_health_drain`` is zero -- a config
        ``MetabolismConfig.__post_init__`` permits -- and an unbounded fast has no
        elapsed fraction of it, so the line says so instead of printing ``0.000`` or
        ``nan``.
        """
        seconds = world.step / DECISION_HZ
        t_starve = starvation_time(self.metabolism)
        if not math.isfinite(t_starve):
            return f"bio {seconds:6.1f}s  t_starve infinite: no starvation clock"
        starved = seconds / t_starve
        days = starved * BIO_ANCHOR_DAYS
        return (
            f"bio {starved:6.3f} t_starve  {days:5.1f} d "
            f"({BIO_ANCHOR_NAME} anchor {BIO_ANCHOR_DAYS:.0f} d)"
        )

    def _legend_lines(self) -> list[str]:
        """Return the small HUD lines: provenance label, overlay states, controls.

        Empty without view state, matching :meth:`_hud_lines`. Reads the fonts, so
        it has to be called through a render.

        The provenance label gets a line of its own. Appended to a large-font
        counts line it overran the window by 466 to 574px on every realistic run
        name, which cut ``prey:TRAINED`` down to ``prey:TRAINE`` on the published
        ``--stochastic`` command. ``scripts/watch.py`` states that random
        behaviour must never be mistaken for trained; this label is the on-screen
        half of that guarantee, so it is drawn in :attr:`_legend_font` -- where
        every label the configs in ``configs/`` can produce fits with room to
        spare -- and passed through :func:`fit_text`, so anything longer is marked
        as shortened rather than cut off silently.
        """
        overlays = self.render_overlays
        if overlays is None:
            return []
        states = " ".join(
            f"{position + 1}:{name}{'+' if overlays.overlays[name] else '-'}"
            for position, name in enumerate(OVERLAY_ORDER)
        )
        # The counts line abbreviates to ``(0d 4u)`` in a reproduction arena because
        # the spelled-out form is 960px against a 710px panel; this is where the two
        # letters are explained, and it is appended only in the arena that uses them
        # so no pre-Milestone-9 legend line changes.
        if self.reproduction.enabled:
            states = f"{states}  d dead, u unborn"
        return [
            fit_text(overlays.policy_label, self._legend_font, HUD_TEXT_PX),
            states,
            KEY_LEGEND,
        ]

    def _draw_hud(self, pygame: Any, world: WorldState) -> None:
        """Draw the count panel, the provenance label and the key legend.

        The panel sits in its own strip below the arena so it hides nothing, and
        the counts are drawn large on purpose: they are the ground truth against
        which a viewer checks its own reading of the arena. What is drawn is
        decided by :meth:`_hud_lines` and :meth:`_legend_lines`; this method only
        places it.
        """
        top = WINDOW_PX
        pygame.draw.rect(self._screen, COLOR_PANEL, (0, top, WINDOW_PX, HUD_PX))
        pygame.draw.line(self._screen, COLOR_OBSTACLE, (0, top), (WINDOW_PX, top), 1)

        for index, line in enumerate(self._hud_lines(world)):
            surface = self._hud_font.render(line, True, COLOR_HUD)
            y = top + HUD_LINE_TOP_PX + index * HUD_LINE_STEP_PX
            self._screen.blit(surface, (HUD_MARGIN_PX, y))

        # Dim font but not dim colour: the label is the smallest line on the panel
        # and the one carrying the most consequential claim.
        colors = (COLOR_HUD, COLOR_HUD_DIM, COLOR_HUD_DIM)
        for index, line in enumerate(self._legend_lines()):
            surface = self._legend_font.render(line, True, colors[index])
            y = top + LEGEND_TOP_PX + index * LEGEND_STEP_PX
            self._screen.blit(surface, (HUD_MARGIN_PX, y))

    def close(self) -> None:
        """Tear down the Pygame window if one was opened."""
        if self._screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._screen = None
            self._clock = None
            self._font = None


def run_debug_window(seconds: float = DEBUG_SECONDS, seed: int = 0) -> None:
    """Drive the arena with random actions in a visible window.

    Args:
        seconds: Wall-clock duration of the debug session.
        seed: Seed for both the arena and the random action stream.
    """
    env = ApexMatrixEnv(render_mode="human")
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    deadline = time.perf_counter() + seconds
    try:
        while env.agents and time.perf_counter() < deadline:
            actions = {
                agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                for agent_id in env.agents
            }
            env.step(actions)
    finally:
        env.close()


if __name__ == "__main__":
    run_debug_window()
