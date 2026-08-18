"""Sensory pipeline for Apex Matrix agents.

This is the lowest-level module in ``src.envs``: it owns the shared world
constants and the world representation, so that ``rewards`` and ``core_env``
can both import from here without a circular import.

The world is **structure of arrays**. :class:`WorldState` owns one contiguous
array per attribute, indexed by agent row; row order is the environment's
``possible_agents`` order and never changes. Agents die by flipping a bit in
``alive``, never by being removed, so every array keeps a stable layout for the
whole episode and every hot loop is a whole-array operation.

:class:`AgentState` survives as a *view* onto one row. It exists so that reward
code, rendering and tests can say ``agent.position[:] = (100.0, 100.0)`` and
have it land in the underlying array. Incidental, once-per-step access goes
through the view; anything that would otherwise run per agent per physics tick
goes straight to the arrays.

The 155-element observation vector is laid out as::

    [  0:  8)  self state
    [  8: 88)  raycast sensory array (16 beams)
                 [  8: 24)  16 normalized distances, contiguous
                 [ 24: 88)  (16, 4) one-hot entity type, row-major flattened
    [ 88:136)  local spatial density (4 nearest allies + 4 nearest enemies,
               6 fields each)
    [136:144)  global signals
    [144:152)  identity: a one-hot over the agent's own slot within its own team
    [152:155)  reproduction: own sex, own pregnancy, own gestation progress

The reproduction block and the density block's sixth field are Milestone 9's, and they
are one mechanism split across two blocks because they answer two different questions. A
neighbour's **sex** is what lets an agent tell a mate from a rival; without it mating
cannot be learned at all, which is the defect that voided Milestone 3b -- a mechanic
whose state is absent from the observation. **Own** sex and pregnancy are
proprioceptive: a pregnant female whose top speed and thrust are scaled by
``ReproductionConfig.pregnant_speed_scale`` cannot learn to behave differently while
carrying unless it can perceive that it is carrying.

Two channels rather than one carry pregnancy, and the reason is the same one
:data:`ABSENT_NEIGHBOR_HEALTH` exists for. ``pregnant`` is a flag and
``gestation_progress`` is elapsed gestation over ``gestation_steps``, so a female who
conceived this step reads ``(1.0, 0.0)`` and one who is not pregnant reads
``(0.0, 0.0)``. A progress channel alone would make those two states the same float.

The identity block is Milestone 8's and it is the first channel in this vector that
says nothing about the world. Every earlier one is a measurement of the arena; this one
is the answer to "which animal am I". It exists because all four Predators run **one
shared network** -- ``MAPPOTrainer`` keeps one actor per team -- so identical policies
in identical situations produce identical actions and cannot hold complementary roles
at the same moment. Encirclement is a division of labour: one animal drives while
another waits on the far side, and a single policy could only produce that by
conditioning on an observation that happens to differ. Nine mechanisms failed while
that was true. See :class:`IdentityConfig` for why the block is appended rather than
inserted, and why it is a one-hot rather than a scaled slot number.

The density block carries ``[distance, bearing, health, closing, crossing, sex]``
per neighbour -- six fields, and ``sex`` is Milestone 9's sixth, described a few
paragraphs up. ``health`` is Milestone 3c's: before it, ``health`` appeared only as an
agent's own self-state index 3, so a Prey at 1 health three metres in front of a
Predator changed **zero bits** of that Predator's observation and zero bits of the
centralized state -- the whole damage mechanic was invisible to every agent meant to
learn from it, and Milestone 3b's "packs did not emerge" was a statement about
unobservable information rather than about damage-based coordination.

``closing`` and ``crossing`` are Milestone 6's, and they are the same defect in the
same block one milestone later. Through Milestone 5 a neighbour slot said where a
teammate *stood* and how hurt it was, and nothing about where it was going -- a still
photograph. Meanwhile :func:`build_global_state` has given the **critic**
``[x, y, vx, vy, alive, is_predator, health]`` since Milestone 3c, so the value
function could tell that two Predators were converging while no actor was equipped to
do it; measured, negating one teammate's velocity moved 0 of the observer's 120 floats
and exactly 2 cells of the centralized state
(``scripts/m6_intent_report.premise``). You cannot lead a pass, cut off an escape or
take the far side of a prey from a teammate whose direction you cannot read.

The raycast type channel is a true one-hot over Obstacle/Predator/Prey/Food. A
single scaled type code fits in fewer floats but asserts an ordering --
obstacle < predator < prey < food -- that does not exist, and the network would
have to spend capacity unlearning it.

``build_global_state`` sits alongside the per-agent observation and produces the
centralized view a MAPPO critic consumes: a fixed-width block over the full
agent roster, so its layout never shifts as agents die.

Milestone 5 adds the first per-team physics to this module, in :class:`TraitConfig`,
and it touches the sensory pass in two places rather than one:

* **The velocity normalizer is per row**, because the speed ceiling is. Dividing
  every agent by one global figure while the teams run at different ceilings saturates
  the fast team and confines the slow one to part of its range. Each agent's two
  velocity channels are divided by its own sprint ceiling, which is the exact
  supremum of the speed it can reach.
* **A frozen Prey drops out of Predator raycasts beyond ``flush_distance``.** Prey
  beams and Predator-on-Predator beams are untouched. It is implemented in both the
  reference builder and the batched one, and the two are held together by
  ``test_the_hiding_rule_agrees_between_both_observation_paths``. Note what it does
  **not** touch: the local density block still reports the four nearest enemies at any
  range and through obstacles, so a concealed Prey remains observable on a second
  channel. That is a limit on how much this trait can do, it is measured rather than
  assumed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

# --- Observation layout -----------------------------------------------------
OBS_DIM = 155
SELF_STATE_DIM = 8
RAYCAST_DIM = 80  # 16 distances + a (16, 4) one-hot entity type
DENSITY_DIM = 48  # 8 neighbours x NEIGHBOR_FIELDS
GLOBAL_DIM = 8
# Milestone 8. Width of the identity one-hot: the agent's own slot within its own
# team. 8 is the largest team the shipped roster has -- 4 Predators and 8 Prey -- and
# it is a fixed layout width rather than a config field, for the reason the block
# order gives: the actor's input width is this constant, and making it a function of
# the roster would make the network width one too. A roster with a team larger than
# this is refused at world construction rather than silently given an agent with no
# identity in the channel that exists to identify it; see :class:`IdentityConfig`.
IDENTITY_DIM = 8
# Where that block starts. Appended after the global signals rather than inserted, so
# every index the rest of this project computes off ``SELF_STATE_DIM + RAYCAST_DIM``
# still points at the same float it did at 136 -- the motion-channel ablation, the
# neighbour-distance ablation and the saturation check among them.
IDENTITY_START = SELF_STATE_DIM + RAYCAST_DIM + DENSITY_DIM + GLOBAL_DIM
# Milestone 9. Own sex, own pregnancy flag, own gestation progress -- the three
# proprioceptive floats reproduction adds. Appended after the identity block for the
# reason that block was appended after the global signals: every index computed off
# ``SELF_STATE_DIM + RAYCAST_DIM`` keeps pointing at the float it pointed at, and the
# identity ablations keep reading the identity block.
REPRO_DIM = 3
REPRO_START = IDENTITY_START + IDENTITY_DIM

# --- Global (centralized critic) state layout -------------------------------
# NINE floats per agent, since Milestone 9:
# [x, y, vx, vy, alive, is_predator, health, sex, gestation].
#
# This comment read "Seven floats" directly above a ``GLOBAL_STATE_PER_AGENT = 9``
# for the whole of Milestone 9: the two numbers a reader of this block needs were on
# adjacent lines and disagreed. The constant is the authority; the prose is now the
# same number.
#
# ``health`` was added in Milestone 3c for the same reason it was added to the
# density block: the critic could not represent "this prey is nearly dead", so it
# could not credit the state that makes converging on a wounded target valuable,
# and the advantage the actor trained on carried no signal about the mechanic.
# ``sex`` and ``gestation`` are Milestone 9's, and they are here for exactly the
# reason ``health`` is. A pregnant female is a state the arena treats differently --
# she is slower, and she is about to pay ``OFFSPRING_REWARD`` to two agents -- so a
# critic that cannot represent it cannot value it, and the advantage the actor trains
# on would carry no signal about the mechanic this milestone exists to measure. That is
# Milestone 3c's finding restated: the whole damage mechanic was invisible to the value
# function, and "packs did not emerge" was a statement about unobservable information.
GLOBAL_STATE_PER_AGENT = 9

NUM_BEAMS = 16
BEAM_INCREMENT_DEG = 360.0 / NUM_BEAMS  # 22.5 degrees
MAX_RAY_RANGE = 60.0
NUM_ENTITY_TYPES = 4  # Obstacle, Predator, Prey, Food
NEIGHBORS_PER_TEAM = 4
# Fields carried per ranked neighbour in the density block:
# ``[distance, bearing, health, closing, crossing, sex]`` -- SIX, not five. The
# constant below is the authority and this list undercounted it through the whole
# of Milestone 9; ``sex`` is field 5 and is documented immediately after it.
#
# The last two are Milestone 6's, and they are **relative motion resolved in the line
# of sight to that neighbour** rather than raw world-frame ``(vx, vy)``:
#
# * ``closing``  -- the component along the line of sight, signed so that positive
#   means the gap is shrinking. It is exactly ``-d(distance)/dt`` normalized, i.e. the
#   time derivative of field 0.
# * ``crossing`` -- the perpendicular component, positive anticlockwise. It is
#   ``d(bearing)/dt * distance`` normalized, i.e. the derivative of field 1 up to the
#   range factor, and it is what says a teammate is sweeping across ahead of you.
#
# **Why this frame and not ``(vx, vy)``.** Raw world velocity would make the policy
# learn the coordinate transform before it could use the information: to know whether a
# teammate is closing, it would have to rotate that velocity into the bearing it read
# from another channel, for each of eight slots, and do it again every step.
# Interception is computed in the line-of-sight frame -- closing rate and bearing rate
# are the two quantities a pursuit law is written in -- so the observation is put in
# that frame directly. The two are information-equivalent given the bearing channel,
# which is the point: the transform is free here and has to be learned there.
#
# **Why RELATIVE and not the neighbour's own velocity.** The channel is the
# neighbour's velocity component along the line of sight, and its normalizer is the
# maximum relative speed two agents can have; the relative reading is the one that
# normalizer describes and the one the block is consistent with. Fields 0 and 1 are
# already relative -- distance and bearing are relative position -- so fields 3 and 4
# being their derivatives makes the slot a complete first-order state of the pair's
# geometry. It also gives the right answer to the question the mechanic is about: two
# Predators running side by side at the same speed are holding formation, and read 0 on
# both channels, while the neighbour-absolute reading would report a large closing speed
# for a gap that is not closing at all.
NEIGHBOR_FIELDS = 6
# Field 5 is Milestone 9's ``sex``, and it is the channel without which mating cannot be
# learned: an agent that cannot tell a female teammate from a male one cannot tell a
# mate from a rival, and every candidate looks the same. It sits in the density block
# rather than the raycast because sex is a property of a ranked *individual*, and the
# beam channel resolves an entity *class*.
# Health field of a density slot with no neighbour in it.
#
# **-1.0, and it has to be outside the live range rather than merely low.** A
# living agent's health is strictly positive -- health reaching zero is what kills
# it, and the density block ranks living agents only -- so a live reading lies in
# ``(0, 1]``. Padding with 1.0 would advertise an absent neighbour as a
# full-health one, and padding with 0.0 would make "no neighbour" indistinguishable
# from "a neighbour on the point of death", which is the single reading this
# channel exists to deliver. -1.0 is reachable by no live agent and survives the
# ``[-1, 1]`` clip intact.
ABSENT_NEIGHBOR_HEALTH = -1.0
# Sex, as the density block and the reproduction block both report it. Signed rather
# than one-hot because there are exactly two sexes, so a sign is a complete encoding
# and asserts no ordering a one-hot would be needed to avoid -- unlike the entity type
# channel, where obstacle < predator < prey < food is a fiction the network would have
# to unlearn.
#
# **0.0 is unreachable by a live sexed agent**, which is what makes it the honest pad,
# by the same argument as ABSENT_NEIGHBOR_HEALTH above: an empty neighbour slot and an
# arena with no sexes in it both read 0.0, and neither can be confused with a female or
# a male. Padding with -1.0 would advertise every absent slot as a male neighbour.
SEX_FEMALE = 1.0
SEX_MALE = -1.0
SEX_NONE = 0.0
# Metres below which the line of sight to a neighbour is treated as degenerate, so the
# unit vector the motion channels project onto stays finite. Two live agents cannot
# actually reach zero separation -- contact resolution pushes them apart at
# ``2 * AGENT_RADIUS`` -- so this is a guard against a division rather than a modelling
# choice, and at any separation the arena can produce it changes nothing.
MIN_SIGHT_LINE = 1e-6

# --- Shared world constants -------------------------------------------------
ARENA_SIZE = 200.0
ARENA_DIAGONAL = float(np.sqrt(2.0) * ARENA_SIZE)
# The **default** top speed, and a default rather than a global as of Milestone 5:
# :class:`TraitConfig` carries one ceiling per team and both of them start here, so
# an arena built without traits is the arena every figure before this milestone was
# measured in. Read ``MAX_SPEED`` as "what both teams get unless a config says
# otherwise", never as "the speed limit of this world" -- it is not even the
# fastest an agent can go today. See :func:`sprint_cap`.
MAX_SPEED = 12.0
SPRINT_MULTIPLIER = 1.6
# Commanded speed at or below which an agent counts as stopped. The metabolic
# resting branch and Milestone 5's freeze-to-hide predicate key on the same
# threshold, which is why it lives here rather than in ``core_env``: the sensory
# pass now needs it, because a frozen Prey is what the hiding rule conceals.
# ``core_env`` re-exports it, so every existing import still resolves.
MOVING_SPEED_EPS = 0.1
# Metres a Predator's strike reaches. Here for the same reason, because
# :class:`TraitConfig` refuses a ``flush_distance`` below it: a Prey that cannot be
# seen at the range it can be killed from is invisible rather than hidden, and the
# order that specified hiding refused absolute invisibility by name. The 60 degree
# arc that goes with it stays in ``core_env``; nothing outside strike resolution
# reads that.
STRIKE_RANGE = 5.0
MAX_STAMINA = 100.0
MAX_HEALTH = 100.0
MAX_ENERGY = 100.0
STRIKE_COOLDOWN_STEPS = 10
AGENT_RADIUS = 1.5
FOOD_RADIUS = 1.5
# Sentinel for ``WorldState.steps_since_struck`` on an agent that has never been
# hit. Larger than any episode, so it can never be mistaken for a recent strike
# and never overflows int32 by being incremented.
NEVER_STRUCK = 1_000_000

PREDATOR = "predator"
PREY = "prey"


class EntityType(IntEnum):
    """Entity classes a raycast beam can resolve.

    ``EMPTY`` is the sentinel for a beam that hit nothing; it occupies no
    one-hot slot, so the one-hot width is ``NUM_ENTITY_TYPES`` (4), not 5.
    """

    EMPTY = 0
    OBSTACLE = 1
    PREDATOR = 2
    PREY = 3
    FOOD = 4


@dataclass(frozen=True)
class TraitConfig:
    """Per-team biological traits: how fast each team runs, and whether Prey hide.

    Milestone 5, and the first block that is not shared by both teams. Both defaults
    reproduce the pre-Milestone-5 arena exactly -- one top speed for everyone, no
    hiding -- which is the property that lets a run recording no ``traits`` block be
    replayed under these values instead of refused. See
    :func:`src.visualization.run_loader.resolve_traits_config`, which argues that at
    length and is where the asymmetry between this block and ``metabolism`` lives.

    **Read the two speeds as ceilings, not as achievable speeds.** They are
    different quantities in this arena and the gap between them decided the design
    of this milestone. Velocity integrates as
    ``v <- (v + THRUST_ACCEL * DT) * LINEAR_DAMPING``, whose fixed point at full
    thrust is exactly ``core_env.DRAG_LIMITED_SPEED`` = 16.0 m/s -- **above** the
    shipped cruise ceiling of 12.0 and **below** the shipped sprint ceiling of
    19.2. Three consequences, each measured rather than assumed
    (``scripts/m5_hare_report.py``):

    * The sprint ceiling has never bound anything. A sprinting agent tops out at
      16.0, not 19.2.
    * A ceiling above 16.0 is not a top speed at all. Splitting the teams at 12.0
      against 15.0 -- prey 1.25x predator, as first specified -- leaves both sprint
      ceilings (19.2 and 24.0) unreachable, so both teams would still top out at
      16.0 and the asymmetry would be **exactly zero** in the regime a chase happens
      in.
    * The cruise ceiling barely binds either. On the reference arm 0.14% of Predator
      and 0.28% of live Prey agent-steps reach it at all, and the median agent runs at
      24-28% of it, so raising a team's ceiling changes what happens on a fraction of a
      percent of steps. ``scripts/m5_hare_report.py`` re-measures both figures per arm.

    So the arms place both ceilings *below* the drag limit, which is what makes the
    ratio between them real. The ratio itself is fixed by design: prey
    ceiling = 1.25x predator ceiling, in cruise and in sprint alike, because
    ``SPRINT_MULTIPLIER`` stays shared.
    """

    predator_max_speed: float = MAX_SPEED
    prey_max_speed: float = MAX_SPEED
    # Whether a Prey at or below ``MOVING_SPEED_EPS`` drops out of **Predator**
    # raycasts beyond ``flush_distance`` metres. Prey still see each other, and
    # Predators still see each other. Off by default, so the reference arena is
    # untouched and every pre-Milestone-5 run replays as itself.
    prey_freeze_hiding: bool = False
    # Metres inside which a frozen Prey is seen normally. 10.0 m is two strike
    # ranges: far enough that a Predator which has closed to killing distance can
    # always see what it is about to hit, and a sixth of the 60 m sensor range, so
    # the trait has something to remove. Inert while ``prey_freeze_hiding`` is off.
    flush_distance: float = 10.0

    def __post_init__(self) -> None:
        """Reject traits that immobilise a team or make a frozen Prey invisible.

        Degeneracy boundaries and nothing more, in the same spirit as
        :meth:`src.envs.core_env.MetabolismConfig.__post_init__`. Whether a
        *reachable* pair of ceilings is a good pair is what the arms measure; these
        only refuse the settings under which the arm would measure nothing:

        * a ceiling at or below zero pins a team to the spot, so one population
          simply cannot play,
        * a ``flush_distance`` below ``STRIKE_RANGE`` makes a frozen Prey unseen at
          the range it can be killed from, which is absolute invisibility wearing a
          distance, and it is refused by name --
          a Prey that can never be found while still freezes forever and the arm
          measures a degenerate equilibrium,
        * a ``flush_distance`` at or above ``MAX_RAY_RANGE`` removes nothing at all,
          because no beam returns anything past its own range. That arm would be the
          control while claiming to be the treatment, which is worse than a bad
          level.

        Raises:
            ValueError: A ceiling is non-positive, or ``flush_distance`` falls
                outside ``[STRIKE_RANGE, MAX_RAY_RANGE)``.
        """
        for team, speed in (
            ("predator_max_speed", self.predator_max_speed),
            ("prey_max_speed", self.prey_max_speed),
        ):
            if speed <= 0.0:
                raise ValueError(
                    f"{team} must be positive, or that team cannot move at all and "
                    f"the arena has one population in it: got {speed}"
                )
        if self.flush_distance < STRIKE_RANGE:
            raise ValueError(
                "flush_distance must be at least STRIKE_RANGE "
                f"({STRIKE_RANGE}), or a frozen Prey is unseen at the range it can "
                "be killed from -- which is invisibility rather than hiding, and a "
                "Prey that can never be found while still freezes forever: got "
                f"{self.flush_distance}"
            )
        if self.flush_distance >= MAX_RAY_RANGE:
            raise ValueError(
                "flush_distance must be below MAX_RAY_RANGE "
                f"({MAX_RAY_RANGE}), or hiding removes nothing at all -- no beam "
                "returns anything past its own range -- and the arm is the control "
                f"while claiming to be the treatment: got {self.flush_distance}"
            )

    def cruise_ceilings(self, is_predator: NDArray[np.bool_]) -> NDArray[np.float32]:
        """Return each roster row's speed ceiling while not sprinting."""
        return np.where(
            is_predator, self.predator_max_speed, self.prey_max_speed
        ).astype(np.float32)

    def sprint_ceiling(self, team: str) -> float:
        """Return one team's sprint ceiling in m/s, as a plain float.

        The scalar form of :meth:`sprint_ceilings`, and it exists for the neighbour
        motion channels: their normalizer is the **sum** of two agents' ceilings, which
        is the exact supremum of the relative speed a pair can reach, and one of those
        agents may belong to a team that is currently extinct -- so it cannot be read
        out of ``WorldState.sprint_speed`` by row.

        Both observation paths take the normalizer from here rather than from the
        world's float32 array, and that is deliberate: the batched pass and the
        reference builder are held to **exact** equality on the density block
        (``test_batched_observations_match_the_reference_implementation`` asserts
        ``DENSITY_TOLERANCE = 0.0``), so the two must divide by the same float and not
        by two roundings of the same quantity.
        """
        speed = self.predator_max_speed if team == PREDATOR else self.prey_max_speed
        return float(SPRINT_MULTIPLIER * speed)

    def sprint_ceilings(self, is_predator: NDArray[np.bool_]) -> NDArray[np.float32]:
        """Return each roster row's speed ceiling while sprinting.

        ``SPRINT_MULTIPLIER`` is shared: sprint buys the same 1.6x to both teams, so
        a per-team split of the cruise ceiling carries through to the sprint one and
        the ratio between the teams is the same in both regimes.
        """
        return (SPRINT_MULTIPLIER * self.cruise_ceilings(is_predator)).astype(
            np.float32
        )


@dataclass(frozen=True)
class IdentityConfig:
    """Whether an agent can tell which member of its own team it is.

    Milestone 8, and the last structural candidate for the missing coordination. Nine
    mechanisms have failed to produce pack hunting and every one of them changed the
    world: a proximity reward, damage sharing, visible wounds, a priced swing, more
    time, a chase asymmetry, concealment, a teammate's readable motion, and a carcass
    that feeds every contributor in full. What none of them touched is that the four
    Predators are one function of one observation, so they cannot be a chaser and a
    blocker at the same moment. This block is the cheap test of that: give the shared
    network something to condition on. Separate networks is the expensive test -- 4x
    the parameters on a quarter of the data each -- and a null result there would be
    ambiguous between "not the answer" and "not enough data".

    **A one-hot, not a scaled slot number.** A normalized index would assert an
    ordering between agents -- predator 0 < predator 1 < predator 2 -- that does not
    exist, which is the defect the ordinal entity codes were removed for in Track B and
    the reason the raycast type channel is a true one-hot. The network would have to
    spend capacity unlearning the ordering before it could use the identity.

    **What ``visible`` is for, and what it is not.** With it clear the block is present
    and zeroed: the observation is still ``OBS_DIM`` wide, so this is not a way to
    replay a 136-wide checkpoint. It has exactly three users, and none of them is a
    trained arm of this milestone:

    * a run that predates Milestone 8, which recorded no identity block and whose
      policies never saw the channel. ``resolve_identity_config`` resolves an absent
      block to ``visible=False`` rather than to these defaults for that reason -- and
      such a run is refused on width anyway, which is the check that actually stops it
      being replayed as though it were an M8 arm,
    * an arena whose roster is larger than :data:`IDENTITY_DIM`. A team of 16 cannot be
      one-hot encoded in 8 floats, and this project builds 8+16, 5+9 and 32+64 arenas
      for balance and throughput work. Those declare no identity channel instead of
      being handed a block that cannot describe them,
    * the probe test that pins ``build_env`` to each run's own setting, which can only
      fail on a run whose block differs from the shipped default.
    """

    visible: bool = True


@dataclass(frozen=True)
class ReproductionConfig:
    """Sex, mating, gestation and birth: population as a state variable.

    Milestone 9, and it is the first block that changes the **unit of selection**.
    Every earlier one moved a reward, a sensor or a rate inside a fixed roster over a
    bounded episode; this one lets the roster's live count go up as well as down.

    **The mechanism is a dormant slot being activated, not an array growing.** The
    roster is ``num_predators + extra_predator_slots`` rows from the first ``reset``,
    the extra rows start with ``alive`` clear, and a birth flips one of them on at the
    mother's position. So the critic's width, the rollout buffers' width and
    PettingZoo's ``possible_agents`` are all as fixed as they were before, and a
    dormant row is **indistinguishable from a dead one** to every observer in the
    arena: it is absent from :func:`collect_occluders`, unrankable in the density
    block, not a strike target, and reads ``alive = 0`` to the critic.

    **A dormant slot is never recycled.** Only a row that has not yet been born into
    can be born into, so a birth into a full roster **fails** rather than reusing a
    corpse. That is deliberate, and it is what keeps the rollout buffer honest: a slot
    holding two agents in one episode would chain the second one's returns back through
    the first one's transitions, and it would carry the dead agent's standing rows and
    columns of ``damage_dealt`` into a newborn.

    **Every default here is the pre-Milestone-9 arena.** ``enabled`` False means no sex
    is assigned, no mating predicate is evaluated, no roster row is dormant, and the
    three reproduction floats and the density block's sex field are all 0.0 -- the same
    shape of default as ``TraitConfig.prey_freeze_hiding`` and
    ``CarcassConfig.undivided_capture_credit``. The two extra-slot counts default to 0
    for the same reason, so even an enabled arena cannot grow until somebody says how
    far.

    **What is NOT here is a price.** ``offspring_credit`` decides *whether* a birth
    credits its parents; what a birth is worth is
    :data:`~src.envs.rewards.OFFSPRING_REWARD`, which no config can reach. That is the
    same line ``undivided_capture_credit`` sits on, and
    ``test_the_trainer_exposes_no_reward_coefficient`` is what holds it.

    **Mating is a predicate on proximity, not an action.** The action space is four
    channels and Milestone 9 adds none, so an eligible pair mates by being close while
    fed rather than by pulling a trigger. That is a real limit on what the staging can
    show and it is stated here rather than in a report: an agent's only lever over
    reproduction is *where it goes*, so Stage A produces births by accident and the
    Stage A/Stage B comparison is a comparison of birth **rates**, never of zero
    against nonzero.
    """

    # Whether any of this is switched on at all. False is the pre-Milestone-9 arena
    # exactly, not a disabled feature: with it clear, ``WorldState`` assigns no sex,
    # ``ApexMatrixEnv`` evaluates no mating predicate, and every float this block adds
    # to the observation is zero -- which is the same reading an absent neighbour gives,
    # by construction of :data:`SEX_NONE`.
    enabled: bool = False
    # Dormant rows added to each team's roster **beyond** its live population. The
    # roster cap is ``num_predators + extra_predator_slots``, so 0 is a roster with no
    # room in it and every birth fails at the cap. Stated as a surplus rather than as a
    # cap so that no setting can name a roster smaller than the population it has to
    # hold.
    #
    # The cost of a larger cap is memory and compute over the **maximum** roster rather
    # than the live one: the raycast pass, the density ranking and the critic's state
    # all scale with it, and each team's rollout buffer allocates ``capacity x cap x
    # obs_dim`` whether or not those rows ever live.
    extra_predator_slots: int = 0
    extra_prey_slots: int = 0
    # Probability an agent is female, at spawn and at birth alike, drawn per agent from
    # the episode's own generator. Even by default.
    #
    # Drawn rather than dealt out in slot order, and that is deliberate: an alternating
    # assignment would make sex a function of the roster index, which is the quantity
    # ``team_slot`` and the identity one-hot already encode, so the two channels would
    # be the same channel wearing different scales. The cost is that a four-Predator
    # team is single-sexed in about an eighth of episodes and simply cannot reproduce in
    # them, which is a fact about a small population rather than a defect.
    female_ratio: float = 0.5
    # Metres inside which an eligible pair mates. 4.0 is ``CONSUME_RANGE``: a mate has
    # to be reached at the range food has to be reached. Agents do not collide with each
    # other, so this is not bounded below by the body radius.
    mating_range: float = 4.0
    # Energy both parents must hold to mate at all, and what each of them pays for it.
    #
    # Read both against the arena's own arithmetic rather than as tastes. A moving agent
    # burns ``base_drain + move_drain`` = 9.5/s over a 20 s episode, i.e. 190 against a
    # starting 100, so an agent is normally *below* full: a 60 threshold means "has
    # eaten recently", one graze being 55 and one capture 70.
    #
    # ``mating_energy_cost`` 25.0 apiece is the other half of ``newborn_energy`` 50.0,
    # and that identity is the design: **a birth moves energy, it does not create it.**
    # Energy in this arena has exactly two sources, a kill and a graze, and
    # __post_init__ refuses any setting that would make a birth a third one.
    mating_energy: float = 60.0
    mating_energy_cost: float = 25.0
    # Decision steps a parent must wait before mating again, spent by both parents on a
    # successful mating and again by the mother at the birth. 30 steps is 3 s of a 20 s
    # episode, against the 10 step ``STRIKE_COOLDOWN_STEPS``.
    mating_cooldown: int = 30
    # Decision steps a female carries before the birth resolves. 40 steps is 4 s -- a
    # fifth of the default episode, so the speed penalty below is paid over a real
    # fraction of the female's life, and short enough that a birth is reachable inside
    # one 200 step episode rather than only in the longer ones Stage C runs.
    gestation_steps: int = 40
    # What carrying costs, and it is the fitness tradeoff this milestone is built
    # around: reproducing has to cost survival odds, or there is nothing to trade off.
    #
    # It scales **thrust authority as well as the speed ceiling**, exactly as
    # ``wounded_speed_floor`` does, and that is not a detail. Milestone 5 established
    # that the ceiling is not this arena's speed control: thrust against drag converges
    # at ``DRAG_LIMITED_SPEED`` = 16.0 m/s, and only 0.28% of live Prey agent-steps
    # reach the 12.0 cruise ceiling at all. A pregnancy that scaled the ceiling alone
    # would therefore be very nearly inert, which is that mistake in a new costume.
    # Scaling thrust scales the drag-limited terminal speed and the acceleration at
    # every speed below it.
    pregnant_speed_scale: float = 0.7
    # What a newborn starts with. The energy is the two parents' contributions and
    # nothing else; the health is full, because a newborn is not born wounded and
    # Milestone 9 was not asked for a fawn trait.
    newborn_energy: float = 50.0
    newborn_health: float = MAX_HEALTH
    # Whether a successful birth pays ``OFFSPRING_REWARD`` to both parents.
    #
    # False is Stage A and it is the **control**, not neglect. Reproduction is
    # altruistic under per-agent return -- the parent pays energy and, if female, speed,
    # and the benefit accrues to a different agent -- so with this clear the mechanic is
    # pure cost to everyone it touches. True is Stage B, and it pays for an outcome the
    # agent caused rather than a state it occupied, which is the distinction between
    # CAPTURE_REWARD and GRAZING_REWARD, which both shaped behaviour, and the two
    # proximity coefficients, which paid a random policy the same share and produced
    # nothing.
    offspring_credit: bool = False

    def __post_init__(self) -> None:
        """Reject settings under which reproduction measures nothing, or feeds an agent.

        Degeneracy boundaries in the same spirit as
        :meth:`src.envs.core_env.MetabolismConfig.__post_init__`, and the same division
        of labour: whether a *reachable* setting is a good one is what the stages
        measure, and these only refuse the ones under which a stage would measure
        nothing at all. Three of them are the shapes this project has been burned by.

        * **A birth must not create energy.** ``newborn_energy`` above the two parents'
          combined contribution gives energy a source outside eating, which is the same
          degeneracy a negative ``strike_energy_cost`` is refused for. At the defaults
          it is an equality -- 50.0 against 2 x 25.0 -- so a birth moves energy and
          never mints it.
        * **A single-sexed population cannot mate**, so ``female_ratio`` at 0.0 or 1.0
          is an arm that is its own control while claiming to be the treatment. That is
          the ``flush_distance >= MAX_RAY_RANGE`` refusal wearing different units.
        * **``pregnant_speed_scale`` above 1.0 would make pregnancy an advantage**,
          which inverts the fitness tradeoff the whole milestone rests on rather than
          weakening it. 1.0 exactly is permitted, because a costless pregnancy is a
          legitimate one-variable control against a costly one.

        ``mating_energy_cost`` above ``mating_energy`` is refused so that a mating can
        never take a parent below zero energy: the threshold is what the parent holds
        and the cost is what it pays, so cost <= threshold makes the subtraction safe
        without a clamp, and a clamp would silently make the cost smaller than the
        config says it is for exactly the parents least able to afford it.

        Raises:
            ValueError: A setting immobilises reproduction, makes a birth a source of
                energy, makes pregnancy an advantage, or names a negative count.
        """
        for name, count in (
            ("extra_predator_slots", self.extra_predator_slots),
            ("extra_prey_slots", self.extra_prey_slots),
        ):
            if count < 0:
                raise ValueError(
                    f"{name} is a count of dormant roster rows and cannot be negative: "
                    f"got {count}"
                )
        if not 0.0 < self.female_ratio < 1.0:
            raise ValueError(
                "female_ratio must lie strictly inside (0, 1), or the population is "
                "single-sexed, no pair can ever satisfy the mating predicate, and the "
                f"arm is its own control while claiming to be the treatment: got "
                f"{self.female_ratio}"
            )
        if self.mating_range <= 0.0:
            raise ValueError(
                "mating_range must be positive, or no pair is ever in range and "
                f"nothing can reproduce: got {self.mating_range}"
            )
        if not 0.0 <= self.mating_energy <= MAX_ENERGY:
            raise ValueError(
                f"mating_energy must lie in [0, MAX_ENERGY] ({MAX_ENERGY}), or no "
                "agent can afford to mate even on a full stomach and nothing can "
                f"reproduce: got {self.mating_energy}"
            )
        if self.mating_energy_cost < 0.0:
            raise ValueError(
                "mating_energy_cost must not be negative, or mating feeds the parents "
                f"and energy has a source outside eating: got {self.mating_energy_cost}"
            )
        if self.mating_energy_cost > self.mating_energy:
            raise ValueError(
                "mating_energy_cost must not exceed mating_energy, or a parent that "
                "just cleared the threshold is charged more energy than it holds and "
                f"the debt has to be clamped away: got cost={self.mating_energy_cost} "
                f"against threshold={self.mating_energy}"
            )
        if self.mating_cooldown < 0:
            raise ValueError(
                "mating_cooldown is a count of decision steps: got "
                f"{self.mating_cooldown}"
            )
        if self.gestation_steps < 1:
            raise ValueError(
                "gestation_steps must be at least 1, or birth is instantaneous, no "
                "female is ever observably pregnant, and pregnant_speed_scale -- the "
                f"fitness tradeoff this block exists for -- never applies: got "
                f"{self.gestation_steps}"
            )
        if not 0.0 < self.pregnant_speed_scale <= 1.0:
            raise ValueError(
                "pregnant_speed_scale must lie in (0, 1]: 0 immobilises a pregnant "
                "female the instant she conceives, and above 1 pregnancy makes her "
                "FASTER, which inverts the fitness tradeoff rather than weakening it: "
                f"got {self.pregnant_speed_scale}"
            )
        if not 0.0 < self.newborn_energy <= MAX_ENERGY:
            raise ValueError(
                f"newborn_energy must lie in (0, MAX_ENERGY] ({MAX_ENERGY}): a newborn "
                "on zero energy starts starving on its first step and the arm measures "
                f"infant mortality by construction: got {self.newborn_energy}"
            )
        if self.newborn_energy > 2.0 * self.mating_energy_cost:
            raise ValueError(
                "newborn_energy must not exceed what the two parents paid "
                f"(2 x {self.mating_energy_cost} = "
                f"{2.0 * self.mating_energy_cost}), or a birth CREATES energy and "
                "the arena has a third food source that is not a kill and not a "
                f"graze: got newborn_energy={self.newborn_energy}"
            )
        if not 0.0 < self.newborn_health <= MAX_HEALTH:
            raise ValueError(
                f"newborn_health must lie in (0, MAX_HEALTH] ({MAX_HEALTH}), or a "
                f"newborn is born dead: got {self.newborn_health}"
            )


class AgentState:
    """A live view onto one agent row of a :class:`WorldState`.

    Every attribute reads and writes through to the world arrays; the view
    stores no state of its own beyond the row it points at. ``position`` and
    ``velocity`` deliberately return NumPy *views*, not copies, so in-place
    idioms such as ``agent.position[:] = (100.0, 100.0)`` mutate the world.

    Views are created once per :class:`WorldState` and live as long as it does.
    The world never reallocates its arrays -- agents die by flipping ``alive``,
    not by removal -- so a view can never be left pointing at a stale buffer.
    """

    __slots__ = ("agent_id", "row", "world")

    def __init__(self, world: WorldState, row: int) -> None:
        """Bind this view to row ``row`` of ``world``."""
        self.world = world
        self.row = row
        self.agent_id = world.agent_ids[row]

    def __repr__(self) -> str:
        """Return a short identification of the agent this view points at."""
        return f"AgentState({self.agent_id!r}, row={self.row})"

    @property
    def position(self) -> NDArray[np.float32]:
        """Return the writable ``(2,)`` position view for this agent."""
        return self.world.positions[self.row]

    @position.setter
    def position(self, value: NDArray[np.float32]) -> None:
        self.world.positions[self.row] = value

    @property
    def velocity(self) -> NDArray[np.float32]:
        """Return the writable ``(2,)`` velocity view for this agent."""
        return self.world.velocities[self.row]

    @velocity.setter
    def velocity(self, value: NDArray[np.float32]) -> None:
        self.world.velocities[self.row] = value

    @property
    def orientation(self) -> float:
        """Return the facing angle in radians."""
        return float(self.world.orientations[self.row])

    @orientation.setter
    def orientation(self, value: float) -> None:
        self.world.orientations[self.row] = value

    @property
    def stamina(self) -> float:
        """Return remaining stamina."""
        return float(self.world.stamina[self.row])

    @stamina.setter
    def stamina(self, value: float) -> None:
        self.world.stamina[self.row] = value

    @property
    def health(self) -> float:
        """Return remaining health."""
        return float(self.world.health[self.row])

    @health.setter
    def health(self, value: float) -> None:
        self.world.health[self.row] = value

    @property
    def energy(self) -> float:
        """Return remaining energy."""
        return float(self.world.energy[self.row])

    @energy.setter
    def energy(self, value: float) -> None:
        self.world.energy[self.row] = value

    @property
    def sex(self) -> float:
        """Return :data:`SEX_FEMALE`, :data:`SEX_MALE`, or :data:`SEX_NONE`.

        :data:`SEX_NONE` in an arena whose ``ReproductionConfig`` is not enabled, which
        is every arena before Milestone 9. It is the same 0.0 an empty density slot
        reports, and that agreement is deliberate: neither can be read as a sex.
        """
        return float(self.world.sex[self.row])

    @sex.setter
    def sex(self, value: float) -> None:
        self.world.sex[self.row] = value

    @property
    def pregnant(self) -> bool:
        """Return whether this agent is carrying an offspring."""
        return bool(self.world.pregnant[self.row])

    @property
    def gestation(self) -> int:
        """Return decision steps of gestation elapsed, or 0 when not pregnant."""
        return int(self.world.gestation[self.row])

    @property
    def cooldown(self) -> int:
        """Return decision steps remaining before this agent may strike."""
        return int(self.world.cooldown[self.row])

    @cooldown.setter
    def cooldown(self, value: int) -> None:
        self.world.cooldown[self.row] = value

    @property
    def alive(self) -> bool:
        """Return whether this agent is still in the episode."""
        return bool(self.world.alive[self.row])

    @alive.setter
    def alive(self, value: bool) -> None:
        self.world.alive[self.row] = value

    @property
    def is_predator(self) -> bool:
        """Return ``True`` when this agent belongs to the Predator population."""
        return bool(self.world.is_predator[self.row])

    @property
    def team(self) -> str:
        """Return the population name this agent belongs to."""
        return PREDATOR if self.is_predator else PREY

    @property
    def entity_type(self) -> EntityType:
        """Return the raycast entity class this agent presents to sensors."""
        return EntityType.PREDATOR if self.is_predator else EntityType.PREY


def _column(
    value: NDArray[np.float32] | None, count: int, width: int, fill: float
) -> NDArray[np.float32]:
    """Return a ``(count,)`` or ``(count, width)`` float32 array from ``value``."""
    shape = (count,) if width == 1 else (count, width)
    if value is None:
        return np.full(shape, fill, dtype=np.float32)
    return np.asarray(value, dtype=np.float32).reshape(shape).copy()


class WorldState:
    """Full simulation state in structure-of-arrays form.

    One contiguous array per attribute, indexed by agent row. Row order is the
    order of ``agent_ids`` -- the environment's ``possible_agents`` order -- and
    is fixed for the lifetime of the world. Death flips ``alive[row]``; it never
    removes a row, so array shapes, the centralized state width and every
    cached row index stay valid for the whole episode.

    The arrays are mutated in place and never reassigned, which is what lets
    :class:`AgentState` hand out live views into them.
    """

    def __init__(
        self,
        agent_ids: Sequence[str],
        teams: Sequence[str],
        obstacle_positions: NDArray[np.float32],
        obstacle_radii: NDArray[np.float32],
        food_positions: NDArray[np.float32],
        food_active: NDArray[np.bool_],
        positions: NDArray[np.float32] | None = None,
        velocities: NDArray[np.float32] | None = None,
        orientations: NDArray[np.float32] | None = None,
        step: int = 0,
        max_steps: int = 1000,
        time_of_day: float = 0.0,
        arena_size: float = ARENA_SIZE,
        traits: TraitConfig | None = None,
        identity: IdentityConfig | None = None,
        reproduction: ReproductionConfig | None = None,
        alive: NDArray[np.bool_] | None = None,
        sex: NDArray[np.float32] | None = None,
    ) -> None:
        """Allocate the per-agent arrays and bind one view per agent.

        Args:
            agent_ids: Full roster, in the row order the world will keep.
            teams: ``PREDATOR`` or ``PREY`` per agent, aligned with ``agent_ids``.
            obstacle_positions: Obstacle centres, shape ``(k, 2)``.
            obstacle_radii: Obstacle radii, shape ``(k,)``.
            food_positions: Food node positions, shape ``(f, 2)``.
            food_active: Whether each food node is unconsumed, shape ``(f,)``.
            positions: Initial positions; the origin when omitted.
            velocities: Initial velocities; zero when omitted.
            orientations: Initial facing angles; zero when omitted.
            step: Decision steps elapsed.
            max_steps: Decision steps before truncation.
            time_of_day: Day/night phase in ``[0, 1)``.
            arena_size: Side length of the square arena in metres.
            traits: Per-team speed ceilings and the hiding rule; the shipped
                :class:`TraitConfig` defaults when omitted, which is the arena as
                it stood before Milestone 5.
            identity: Whether each agent reads a one-hot of its own slot within its
                own team; the shipped :class:`IdentityConfig` defaults when omitted,
                which is visible. Note that this is the one block whose default is
                **not** the pre-milestone arena -- there is no ``IdentityConfig``
                that describes a 136-wide observation, which is why
                ``resolve_identity_config`` refuses to invent one.
            reproduction: Sex, mating, gestation and birth; the shipped
                :class:`ReproductionConfig` defaults when omitted, which is the arena as
                it stood before Milestone 9 -- no sex, no dormant rows, and three zeroed
                observation floats.
            alive: Which roster rows hold a living agent, all of them when omitted. The
                clear rows are the **dormant** slots a birth can activate, and they are
                written and read exactly as dead rows everywhere in the arena.
            sex: Per-row sex on the :data:`SEX_FEMALE` / :data:`SEX_MALE` scale, all
                :data:`SEX_NONE` when omitted. Assigned by the environment at spawn and
                at birth, and immutable for an agent's life.

        Raises:
            ValueError: A team is larger than :data:`IDENTITY_DIM` while the identity
                channel is visible, so its members cannot all be one-hot encoded.
        """
        count = len(agent_ids)
        self.agent_ids: list[str] = list(agent_ids)
        self.agent_index: dict[str, int] = {
            agent_id: row for row, agent_id in enumerate(self.agent_ids)
        }

        self.positions = _column(positions, count, 2, 0.0)
        self.velocities = _column(velocities, count, 2, 0.0)
        self.orientations = _column(orientations, count, 1, 0.0)
        self.stamina = np.full(count, MAX_STAMINA, dtype=np.float32)
        self.health = np.full(count, MAX_HEALTH, dtype=np.float32)
        self.energy = np.full(count, MAX_ENERGY, dtype=np.float32)
        self.cooldown = np.zeros(count, dtype=np.int32)
        # Decision steps since this agent was last struck, so health regeneration
        # can be withheld from anything under attack. Starts at the sentinel
        # below, which is any value at or above every plausible
        # ``health_regen_delay``: an agent that has never been hit is not "just
        # hit", and starting at zero would suppress regeneration for the first
        # ``health_regen_delay`` steps of every episode for no reason.
        self.steps_since_struck = np.full(count, NEVER_STRUCK, dtype=np.int32)
        # All ones unless the caller names the dormant rows. A dormant row is a roster
        # slot no agent has been born into yet, and it is deliberately the SAME state
        # as a dead one -- absent from the occluders, unrankable as a neighbour, not a
        # strike target, ``alive = 0`` to the critic -- so nothing in the arena needs a
        # third liveness value and no existing path had to learn about one.
        self.alive = (
            np.ones(count, dtype=bool)
            if alive is None
            else np.asarray(alive, dtype=bool).reshape(count).copy()
        )
        # Standing damage attribution, ``[attacker row, victim row]``. Square over
        # the full roster so both axes are world rows and neither needs a second
        # index space; the predator-only half that is always zero costs 37 KB at
        # the 96 agent roster, which is cheaper than a mapping to get wrong.
        #
        # This is what CAPTURE_REWARD and ``capture_energy`` are split by when a
        # prey dies, so it reaches back past the killing step: a wolf that softened
        # a prey ten seconds ago is paid for it. It is **not** a lifetime total --
        # ``ApexMatrixEnv._decay_attribution`` retires each contributor's share in
        # proportion to the health the victim regenerates, so a wound the prey has
        # recovered from is no longer credited to anyone.
        self.damage_dealt = np.zeros((count, count), dtype=np.float32)
        self.is_predator = np.array(
            [team == PREDATOR for team in teams], dtype=bool
        ).reshape(count)
        # Per-team locomotion, resolved once per episode into row-indexed arrays.
        # ``is_predator`` is immutable for the episode, so nothing here can go stale,
        # and the physics cap and the observation normalizer both read these instead
        # of a module constant. At the defaults every row holds MAX_SPEED and the two
        # arrays are the retired globals.
        self.traits = traits or TraitConfig()
        self.max_speed = self.traits.cruise_ceilings(self.is_predator)
        self.sprint_speed = self.traits.sprint_ceilings(self.is_predator)
        # --- Milestone 9: sex, gestation and the dormant/live distinction -------
        self.reproduction = reproduction or ReproductionConfig()
        # SEX_FEMALE / SEX_MALE / SEX_NONE, float32 because it is written straight into
        # the observation. Immutable for an agent's life: sex is assigned at spawn and
        # at birth and never again.
        self.sex = _column(sex, count, 1, SEX_NONE)
        self.pregnant = np.zeros(count, dtype=bool)
        # Decision steps of gestation elapsed. Zero on a female who is not pregnant, so
        # ``pregnant`` carries presence and this carries progress -- see the module
        # docstring for why one channel could not do both.
        self.gestation = np.zeros(count, dtype=np.int32)
        self.mating_cooldown = np.zeros(count, dtype=np.int32)
        # The row that fathered the offspring this row is carrying, -1 for nobody. Kept
        # because OFFSPRING_REWARD is paid to **both** parents at the birth rather than
        # at conception, and the sire may have starved or been eaten in between -- the
        # same situation ``_apply_damage`` handles by paying only living contributors.
        self.sire = np.full(count, -1, dtype=np.int64)
        # Rows that were alive at construction, i.e. spawned rather than born. A row
        # with ``~spawned & alive`` was born during this episode, which is what
        # "generations" counts and what separates a newborn's starvation from an
        # adult's. Nothing in the step path, the observation or the reward reads it: it
        # is the only Milestone 9 array that exists purely to be measured, and a newborn
        # is otherwise indistinguishable from a spawned agent in every path that touches
        # it.
        # A dormant row is emptied of every physiological quantity, so that "dormant"
        # and "dead" are the same state in the ARRAYS and not merely in one presentation
        # function. Without this a dormant row would hold full health, full energy and
        # full stamina, and the critic could tell an unborn slot from a corpse -- every
        # agent that dies in this arena dies AT zero health, by starvation or by a
        # strike, so 100 health beside a clear ``alive`` bit is a reading no dead agent
        # can produce. It also keeps a roster-wide mean from counting phantom full
        # stomachs. :meth:`ApexMatrixEnv._activate_slot` writes all three at a birth.
        empty = ~self.alive
        self.health[empty] = 0.0
        self.energy[empty] = 0.0
        self.stamina[empty] = 0.0
        self.spawned = self.alive.copy()
        # Generation depth per roster row: 0 for every row of the initial roster,
        # ``max(mother, sire) + 1`` at a birth. Written by
        # :meth:`ApexMatrixEnv._activate_slot` and by nothing else.
        #
        # A dormant row starts at 0 and is overwritten the moment it is born into, so
        # the maximum over the whole array is exactly the deepest generation the
        # episode reached -- 0 when nothing was ever born, which is the honest reading
        # rather than a sentinel that has to be filtered out.
        #
        # **Why the maximum of the two parents rather than the mother's.** The claim
        # this array exists to make is that an agent born during the episode became a
        # PARENT during it, and a father is a parent: a generation-0 female carrying a
        # generation-1 male's child has produced a second-generation birth, and a
        # matrilineal count would report it as another first-generation one. Rows are
        # never recycled, so a sire who has since died still carries his own depth and
        # can still be read here.
        #
        # Nothing in the step path, the observation or the reward reads this. Like
        # ``spawned`` beside it, it exists purely to be measured.
        self.generation = np.zeros(count, dtype=np.int32)
        # Rows no agent has EVER been born into, which is the set a birth may draw
        # from. Cleared at a birth and never set again, so a slot holds at most one
        # agent per episode: recycling a corpse's row would put two agents in one
        # rollout-buffer slot, and it would hand a newborn the dead agent's standing
        # row and column of ``damage_dealt``. It starts as ``~alive`` and diverges
        # from ``~spawned`` at the first birth, which is exactly the distinction
        # between 'never used' and 'not there at reset'.
        self.dormant = ~self.alive

        self.obstacle_positions = np.asarray(obstacle_positions, dtype=np.float32)
        self.obstacle_radii = np.asarray(obstacle_radii, dtype=np.float32)
        self.food_positions = np.asarray(food_positions, dtype=np.float32)
        self.food_active = np.asarray(food_active, dtype=bool)
        # Decision steps until a consumed node comes back. Zero on an active
        # node; set when the node is eaten and counted down by the environment.
        # Food has to renew: 12 permanently-consumed nodes cannot feed 8 Prey
        # once Prey burn energy, so without respawn every Prey starves whatever
        # it does and the run trains despair rather than foraging.
        self.food_timer = np.zeros(self.food_active.size, dtype=np.int32)

        self.step = step
        self.max_steps = max_steps
        self.time_of_day = time_of_day
        self.arena_size = float(arena_size)
        self.food_total = max(int(self.food_active.size), 1)

        # is_predator is immutable for the episode, so the per-team row lists
        # are resolved once here instead of on every team query.
        self._roster_rows: dict[str, NDArray[np.int64]] = {
            PREDATOR: np.flatnonzero(self.is_predator).astype(np.int64),
            PREY: np.flatnonzero(~self.is_predator).astype(np.int64),
        }
        # Each row's index within its OWN team's roster, resolved once for the same
        # reason: ``is_predator`` is immutable and death never moves a row, so
        # Predator 2 is slot 2 of the Predator team for the whole episode whether or
        # not slots 0 and 1 are still alive. That is what makes a slot an *identity*
        # rather than a position in the living subset -- a rank among the survivors
        # would change under the agent's feet every time a teammate starved, and a
        # one-hot over it would be a different channel from step to step.
        self.team_slot = np.zeros(count, dtype=np.int64)
        for rows in self._roster_rows.values():
            self.team_slot[rows] = np.arange(rows.size, dtype=np.int64)
        self.identity = identity or IdentityConfig()
        # Refused at construction rather than clipped, wrapped or zero-padded. A team
        # of 16 in an 8-wide one-hot has four readings available and none of them is
        # acceptable: wrapping makes two animals the same animal, clipping makes eight
        # of them the same animal, and an all-zero block gives an agent no identity in
        # the channel whose whole purpose is to identify it -- which is the silent
        # corruption this milestone is most exposed to, because every column would
        # still be computable and every test would still pass. The arenas this project
        # builds above 8 declare ``visible=False`` instead, which is a statement about
        # what the arena has in it rather than a guess.
        if self.identity.visible:
            for team, rows in self._roster_rows.items():
                if rows.size > IDENTITY_DIM:
                    raise ValueError(
                        f"team {team!r} has {int(rows.size)} members and the identity "
                        f"one-hot is {IDENTITY_DIM} wide, so its members cannot all be "
                        "encoded. Widen IDENTITY_DIM -- which widens OBS_DIM and "
                        "retires every checkpoint -- or build this arena with "
                        "IdentityConfig(visible=False), which is what the throughput "
                        "and balance arenas above 8 agents per team do."
                    )
        self.agents: dict[str, AgentState] = {
            agent_id: AgentState(self, row)
            for row, agent_id in enumerate(self.agent_ids)
        }

    def team_rows(self, team: str, alive_only: bool = True) -> NDArray[np.int64]:
        """Return the ascending world rows belonging to ``team``.

        Args:
            team: ``PREDATOR`` or ``PREY``; no other population exists.
            alive_only: Drop rows whose ``alive`` flag is clear.
        """
        rows = self._roster_rows[team]
        return rows[self.alive[rows]] if alive_only else rows

    def team_members(self, team: str, alive_only: bool = True) -> list[AgentState]:
        """Return agent views on ``team``, optionally restricted to living ones.

        Ordering is ascending row index, i.e. roster order. Convenience for
        reward and rendering code; hot paths should use :meth:`team_rows` and
        index the arrays directly.
        """
        return [
            self.agents[self.agent_ids[row]] for row in self.team_rows(team, alive_only)
        ]


@dataclass
class Occluders:
    """Flattened circular geometry that raycasts can intersect.

    Built once per simulation step and shared across all observations, which
    keeps the sensory pass out of a per-agent geometry rebuild. Column order is
    obstacles, then living agents in roster order, then active food.
    """

    centers: NDArray[np.float32]
    radii: NDArray[np.float32]
    types: NDArray[np.int64]
    agent_rows: dict[str, int]
    # Milestone 5. Occluder column of a Prey that is currently frozen, and so is
    # concealed from a Predator's beams beyond ``TraitConfig.flush_distance``. All
    # False unless ``prey_freeze_hiding`` is on, and the raycast paths skip the whole
    # masking step in that case, so the reference arena pays nothing for the trait.
    hidden: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # Occluder column per world agent row, -1 for an agent that is not present
    # (dead). The array form of ``agent_rows``, so the batched pass can blank
    # every agent's own column without a per-agent dictionary lookup.
    agent_columns: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )

    def concealing(self) -> bool:
        """Return whether any occluder is currently concealed."""
        return bool(self.hidden.any())

    def __len__(self) -> int:
        """Return the number of intersectable circles."""
        return int(self.radii.size)


@dataclass
class TeamGeometry:
    """Per-team position, velocity and health matrices, built once per step and shared.

    Ranking neighbours is the hottest operation in the sensory pass, so the
    matrices are stacked once per step rather than once per agent. ``health`` and
    ``velocities`` are aligned row-for-row with ``positions`` so the density block can
    read a ranked neighbour's health and motion without a second lookup into the world.

    ``velocities`` is Milestone 6's, and it is stacked here rather than indexed out of
    the world per neighbour for the same reason the positions are: the ranking is a
    whole-team operation and the motion channels are read off the ranked slots.
    """

    positions: dict[str, NDArray[np.float32]]
    velocities: dict[str, NDArray[np.float32]]
    health: dict[str, NDArray[np.float32]]
    # Milestone 9's, stacked here for the reason the health and velocity matrices are:
    # the ranking is a whole-team operation and the sex channel is read off the ranked
    # slots, not looked up per neighbour.
    sex: dict[str, NDArray[np.float32]]
    rows: dict[str, int]


def collect_team_geometry(world: WorldState) -> TeamGeometry:
    """Stack living positions, velocities, health and sex per team, and each row."""
    positions: dict[str, NDArray[np.float32]] = {}
    velocities: dict[str, NDArray[np.float32]] = {}
    health: dict[str, NDArray[np.float32]] = {}
    sex: dict[str, NDArray[np.float32]] = {}
    rows: dict[str, int] = {}
    for team in (PREDATOR, PREY):
        members = world.team_rows(team)
        positions[team] = world.positions[members]
        velocities[team] = world.velocities[members]
        health[team] = world.health[members]
        sex[team] = world.sex[members]
        for local, row in enumerate(members):
            rows[world.agent_ids[row]] = local
    return TeamGeometry(
        positions=positions, velocities=velocities, health=health, sex=sex, rows=rows
    )


def frozen_prey(world: WorldState) -> NDArray[np.bool_]:
    """Return, per world row, whether that row is a Prey holding still.

    The freeze-to-hide predicate, and it keys on the same ``MOVING_SPEED_EPS`` the
    metabolic resting branch does rather than on a second threshold picked here.
    That agreement is deliberate and is what makes the trait's own trade-off legible:
    a Prey slow enough to be concealed is exactly a Prey slow enough to be charged
    the resting rate, so hiding and resting are the same decision and neither can be
    had without the other. Dead rows are excluded -- a corpse is not hiding, and it
    is not in the occluder set either.

    Read against velocity **after** the step, which is the state the observation is
    built from, not the commanded speed the metabolism branches on three times per
    decision step. The two differ for an agent the wall clamp has stopped: it is
    charged the moving rate and is concealed.
    """
    speed = np.hypot(world.velocities[:, 0], world.velocities[:, 1])
    return world.alive & ~world.is_predator & (speed <= MOVING_SPEED_EPS)


def collect_occluders(world: WorldState) -> Occluders:
    """Flatten obstacles, living agents and active food into ray targets."""
    alive_rows = np.flatnonzero(world.alive)
    food_rows = np.flatnonzero(world.food_active)
    obstacles = int(world.obstacle_radii.size)

    centers = np.concatenate(
        [
            world.obstacle_positions,
            world.positions[alive_rows],
            world.food_positions[food_rows],
        ]
    ).astype(np.float32)
    radii = np.concatenate(
        [
            world.obstacle_radii,
            np.full(alive_rows.size, AGENT_RADIUS, dtype=np.float32),
            np.full(food_rows.size, FOOD_RADIUS, dtype=np.float32),
        ]
    ).astype(np.float32)
    types = np.concatenate(
        [
            np.full(obstacles, int(EntityType.OBSTACLE), dtype=np.int64),
            np.where(
                world.is_predator[alive_rows],
                int(EntityType.PREDATOR),
                int(EntityType.PREY),
            ),
            np.full(food_rows.size, int(EntityType.FOOD), dtype=np.int64),
        ]
    ).astype(np.int64)

    agent_columns = np.full(len(world.agent_ids), -1, dtype=np.int64)
    agent_columns[alive_rows] = obstacles + np.arange(alive_rows.size, dtype=np.int64)
    agent_rows = {
        world.agent_ids[row]: obstacles + column
        for column, row in enumerate(alive_rows)
    }
    # Concealment is a property of the target, so it is resolved here, once per step,
    # alongside the geometry every observation shares. Obstacles and food are never
    # concealed; whether a concealed Prey is actually dropped from a given beam is the
    # observer's business and depends on its team and on the hit distance.
    hidden = np.zeros(radii.size, dtype=bool)
    if world.traits.prey_freeze_hiding:
        hidden[obstacles : obstacles + alive_rows.size] = frozen_prey(world)[alive_rows]
    return Occluders(
        centers=centers,
        radii=radii,
        types=types,
        agent_rows=agent_rows,
        agent_columns=agent_columns,
        hidden=hidden,
    )


# Unit beams at 22.5 degree increments in the agent local frame. Rotating this
# fixed matrix by the agent heading is cheaper than recomputing 16 sin/cos pairs.
_BEAM_ANGLES = np.arange(NUM_BEAMS, dtype=np.float32) * np.deg2rad(BEAM_INCREMENT_DEG)
_BEAM_INDICES = np.arange(NUM_BEAMS)
_BEAM_LOCAL = np.stack([np.cos(_BEAM_ANGLES), np.sin(_BEAM_ANGLES)], axis=1).astype(
    np.float32
)


def beam_directions(orientation: float) -> NDArray[np.float32]:
    """Return the 16 unit beam directions at 22.5 degree increments.

    Beam 0 points along ``orientation``; subsequent beams sweep anticlockwise.
    """
    cos_theta = np.float32(np.cos(orientation))
    sin_theta = np.float32(np.sin(orientation))
    rotation = np.array(
        [[cos_theta, sin_theta], [-sin_theta, cos_theta]], dtype=np.float32
    )
    return _BEAM_LOCAL @ rotation


def cast_rays(
    origin: NDArray[np.float32],
    orientation: float,
    occluders: Occluders,
    exclude_row: int | None = None,
    hide_beyond: float | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Cast 16 beams and resolve the nearest circle hit on each.

    Args:
        origin: Sensor origin, shape ``(2,)``.
        orientation: Facing angle in radians; beam 0 points along it.
        occluders: Circular geometry to intersect.
        exclude_row: Row in ``occluders`` to ignore (the sensing agent itself).
        hide_beyond: Metres past which a concealed occluder is not returned, or
            ``None`` to return everything. Milestone 5's hiding rule; the caller
            decides whether this sensor is subject to it, because it applies to
            Predator beams only.

    Returns:
        ``(distances, one_hot)`` where ``distances`` has shape ``(16,)``
        normalized into ``[0, 1]`` by ``MAX_RAY_RANGE`` (1.0 means no hit) and
        ``one_hot`` has shape ``(16, 4)`` over Obstacle/Predator/Prey/Food.
    """
    directions = beam_directions(orientation)
    hit_types = np.zeros(NUM_BEAMS, dtype=np.int64)
    distances = np.full(NUM_BEAMS, MAX_RAY_RANGE, dtype=np.float32)

    if len(occluders):
        offsets = occluders.centers - np.asarray(origin, dtype=np.float32)
        radii = occluders.radii

        # Ray-circle intersection: project each centre onto each beam, then
        # solve for the near root of the chord it cuts.
        projection = directions @ offsets.T  # (beams, circles)
        centre_sq = np.einsum("md,md->m", offsets, offsets)[None, :]
        half_chord_sq = radii[None, :] ** 2 - (centre_sq - projection**2)
        near = projection - np.sqrt(np.maximum(half_chord_sq, 0.0))
        hits = (half_chord_sq >= 0.0) & (projection > 0.0) & (near <= MAX_RAY_RANGE)
        near = np.where(hits, np.maximum(near, 0.0), np.inf)
        if exclude_row is not None:
            # The sensing agent is itself an occluder; blank its column rather
            # than rebuilding the geometry arrays without it.
            near[:, exclude_row] = np.inf
        if hide_beyond is not None and occluders.concealing():
            # A frozen Prey past the flush distance is not returned, by the same
            # mechanism the sensor's own column uses: the beam passes through it and
            # resolves whatever is behind, rather than stopping on something the
            # observer cannot see. Inside the distance nothing changes.
            near = np.where(
                occluders.hidden[None, :] & (near > hide_beyond), np.inf, near
            )

        nearest = np.argmin(near, axis=1)
        best = near[_BEAM_INDICES, nearest]
        found = np.isfinite(best)
        distances = np.where(found, best, MAX_RAY_RANGE).astype(np.float32)
        hit_types = np.where(found, occluders.types[nearest], int(EntityType.EMPTY))

    one_hot = np.zeros((NUM_BEAMS, NUM_ENTITY_TYPES), dtype=np.float32)
    hit = hit_types > int(EntityType.EMPTY)
    one_hot[hit, hit_types[hit] - 1] = 1.0
    return (distances / MAX_RAY_RANGE).astype(np.float32), one_hot


def pack_raycast(
    distances: NDArray[np.float32], one_hot: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Flatten per-beam distance and one-hot type into the 80-float block.

    Layout is the 16 normalized distances followed by the ``(16, 4)`` one-hot
    flattened row-major, so beam ``b`` owns type slots ``[16 + 4b, 20 + 4b)``.
    A beam that hit nothing contributes an all-zero one-hot row.
    """
    return np.concatenate([distances, one_hot.reshape(-1)]).astype(np.float32)


def self_state_vector(agent: AgentState) -> NDArray[np.float32]:
    """Return the 8-element proprioceptive block for ``agent``.

    Velocity is normalized by **this agent's own** sprint ceiling, which is the
    exact supremum of the speed it can reach: the cap is enforced every physics
    tick and collision response only ever reduces speed, so the two channels are a
    scaled copy of a velocity that provably lies inside the unit disc. That makes
    the map injective and the ``[-1, 1]`` clip a no-op, which is the property
    Milestone 5 needed: with a per-team ceiling, dividing every agent by one global
    figure would leave a fast team's channel saturated and a slow team's confined to
    a fraction of its range. The same defect once appeared as normalizing by the
    cruise cap while sprinting agents ran past it.
    """
    normalizer = float(agent.world.sprint_speed[agent.row])
    return np.array(
        [
            float(agent.velocity[0]) / normalizer,
            float(agent.velocity[1]) / normalizer,
            agent.stamina / MAX_STAMINA,
            agent.health / MAX_HEALTH,
            agent.energy / MAX_ENERGY,
            agent.cooldown / STRIKE_COOLDOWN_STEPS,
            float(np.sin(agent.orientation)),
            float(np.cos(agent.orientation)),
        ],
        dtype=np.float32,
    )


# An empty slot: maximum distance, zero bearing, a health no live agent can present,
# and no motion. Zero is the honest pad for the two motion channels -- an absent
# neighbour is not approaching and not sweeping -- and it needs no sentinel of its own
# because the health field already makes absence unambiguous.
_ABSENT_NEIGHBOR = np.array(
    [1.0, 0.0, ABSENT_NEIGHBOR_HEALTH, 0.0, 0.0, SEX_NONE], dtype=np.float32
)


def _nearest_block(
    agent: AgentState,
    positions: NDArray[np.float32],
    velocities: NDArray[np.float32],
    health: NDArray[np.float32],
    sex: NDArray[np.float32],
    normalizer: float,
    exclude_row: int | None = None,
) -> NDArray[np.float32]:
    """Return ``[distance, bearing, health, closing, crossing, sex]`` for the nearest.

    Distances are normalized by the arena diagonal, bearings are relative to
    facing and scaled into ``[-1, 1]``, and health is normalized by
    ``MAX_HEALTH`` -- the same scale as self-state index 3, so the two readings of
    the same quantity are directly comparable. Unfilled slots are padded with
    :data:`_ABSENT_NEIGHBOR`, so the block width stays constant as populations shrink
    without an absent neighbour reading as a healthy one.

    ``closing`` and ``crossing`` are the neighbour's velocity **relative to this
    agent**, resolved along and across the line of sight and divided by
    ``normalizer``:

    * ``closing`` is positive when the gap is shrinking. It is ``-d(distance)/dt``.
    * ``crossing`` is positive anticlockwise, and it is the **world-frame** bearing rate
      times the range. Deliberately world-frame: the observer's own turning also moves
      the heading-relative bearing in field 1, and that part is something the agent
      commanded and already knows, while an interception is a translational problem.

    Args:
        agent: The sensing agent.
        positions: Candidate positions, shape ``(n, 2)``.
        velocities: Candidate velocities, shape ``(n, 2)``, aligned with ``positions``.
        health: Candidate health, shape ``(n,)``, aligned with ``positions``.
        sex: Candidate sex on the :data:`SEX_FEMALE` / :data:`SEX_MALE` scale, shape
            ``(n,)``, aligned with ``positions``. All :data:`SEX_NONE` in an arena with
            no reproduction in it, which is what makes that block's absence and an
            empty slot read alike.
        normalizer: Metres per second the two channels are divided by. The caller passes
            the sum of the two agents' sprint ceilings, which is the exact supremum of
            the relative speed the pair can reach: the physics cap holds each agent at
            or below its own ceiling on every tick and contact response only ever slows
            one, so the reading provably lies inside ``[-1, 1]`` and the clip is a
            no-op.
        exclude_row: Row to skip, used to drop the sensing agent from its own
            ally matrix.
    """
    block = np.tile(_ABSENT_NEIGHBOR, NEIGHBORS_PER_TEAM)
    if not positions.shape[0]:
        return block

    offsets = positions - agent.position
    distances = np.sqrt(np.sum(offsets**2, axis=1))
    if exclude_row is not None:
        distances[exclude_row] = np.inf

    # A **stable** sort, in both paths, and Milestone 9 is why it has to be said out
    # loud. NumPy's default is quicksort, which breaks an exact distance tie in an order
    # that depends on the index space being sorted -- and the two paths sort different
    # index spaces, this one over the team's own members and :func:`_batch_density` over
    # every living agent. Through Milestone 8 that never mattered, because two agents at
    # exactly equal range is a measure-zero event in a continuous arena. A birth puts a
    # newborn at **exactly** its mother's position, so it is now a normal occurrence,
    # and under an unstable sort the two builders would report the two of them in
    # opposite order and disagree on which sex sits in which slot. Stable in both makes
    # the tie break on ascending world row, which is the convention strike and graze
    # contention already use.
    ranked = np.argsort(distances, kind="stable")[:NEIGHBORS_PER_TEAM]
    ranked = ranked[np.isfinite(distances[ranked])]
    if not ranked.size:
        return block

    bearings = np.arctan2(offsets[ranked, 1], offsets[ranked, 0]) - agent.orientation
    bearings = (bearings + np.pi) % (2.0 * np.pi) - np.pi

    # The unit line of sight to each ranked neighbour, and the relative velocity along
    # and across it. Written in the same order as the batched pass in
    # :func:`_batch_density`, because the two are held to exact equality on this block.
    gap = np.maximum(distances[ranked], MIN_SIGHT_LINE)
    sight_x = offsets[ranked, 0] / gap
    sight_y = offsets[ranked, 1] / gap
    relative_x = velocities[ranked, 0] - agent.velocity[0]
    relative_y = velocities[ranked, 1] - agent.velocity[1]
    # float64 deliberately, and it is not cosmetic: under NEP 50 a Python float is a
    # *weak* scalar, so dividing by ``normalizer`` bare would keep this float32 while
    # the
    # batched pass -- which divides by a per-row float64 array -- would not, and the two
    # paths would land one ulp apart on these two channels. Measured: 7.5e-09 and
    # 1.5e-08, against a density tolerance of exactly zero.
    scale = np.float64(normalizer)

    filled = NEIGHBOR_FIELDS * int(ranked.size)
    block[0:filled:NEIGHBOR_FIELDS] = np.minimum(
        distances[ranked] / ARENA_DIAGONAL, 1.0
    )
    block[1:filled:NEIGHBOR_FIELDS] = bearings / np.pi
    block[2:filled:NEIGHBOR_FIELDS] = health[ranked] / MAX_HEALTH
    block[3:filled:NEIGHBOR_FIELDS] = (
        -(relative_x * sight_x + relative_y * sight_y) / scale
    )
    block[4:filled:NEIGHBOR_FIELDS] = (
        relative_y * sight_x - relative_x * sight_y
    ) / scale
    block[5:filled:NEIGHBOR_FIELDS] = sex[ranked]
    return block.astype(np.float32)


def spatial_density_vector(
    agent: AgentState, world: WorldState, teams: TeamGeometry | None = None
) -> NDArray[np.float32]:
    """Return the 48-element local density block (4 allies, then 4 enemies).

    Six fields per neighbour: ``[distance, bearing, health, closing, crossing, sex]``.
    ``sex`` is Milestone 9's and it is what makes mating learnable at all: without it a
    female teammate and a male one are the same reading, so an agent cannot tell a mate
    from a rival and the only channel that could distinguish them is absent -- the
    defect that voided Milestone 3b. It is reported for **enemy** slots as well as ally
    ones, which is not a symmetry for its own sake: a pregnant female is slower prey,
    and a Predator that cannot see which Prey are female cannot select for the mechanic
    this milestone's central design claim is about. The health field is what makes a
    wound observable to anything other than its victim; without it a Predator three
    metres from a dying Prey reads exactly what it reads from a healthy one. The two
    motion fields are what make a teammate's *direction* observable at all; without them
    a Predator reads the same thing from an ally closing on the same Prey as from one
    leaving.

    **The two normalizers differ, and each is the exact supremum for its own pair.** An
    ally slot is divided by twice this agent's own sprint ceiling; an enemy slot by the
    sum of the two teams' ceilings. That follows Milestone 5's per-row velocity
    normalizer for the same reason: with a per-team ceiling, one global figure leaves
    the fast pair saturated and the slow pair confined to part of its range. Which
    team a slot belongs to is fixed by its position in the block --
    the first four are allies -- so the scale is a constant the network can absorb.

    Args:
        agent: The sensing agent.
        world: Current simulation state.
        teams: Pre-stacked team positions, velocities and health; rebuilt when omitted.
    """
    if teams is None:
        teams = collect_team_geometry(world)
    enemy_team = PREY if agent.is_predator else PREDATOR
    traits = world.traits
    own = traits.sprint_ceiling(agent.team)
    allies = _nearest_block(
        agent,
        teams.positions[agent.team],
        teams.velocities[agent.team],
        teams.health[agent.team],
        teams.sex[agent.team],
        own + own,
        teams.rows.get(agent.agent_id),
    )
    enemies = _nearest_block(
        agent,
        teams.positions[enemy_team],
        teams.velocities[enemy_team],
        teams.health[enemy_team],
        teams.sex[enemy_team],
        own + traits.sprint_ceiling(enemy_team),
    )
    return np.concatenate([allies, enemies]).astype(np.float32)


def global_signal_vector(world: WorldState) -> NDArray[np.float32]:
    """Return the 8-element environmental/global signal block."""
    max_predators = max(int(world.team_rows(PREDATOR, alive_only=False).size), 1)
    max_prey = max(int(world.team_rows(PREY, alive_only=False).size), 1)
    predators = int(world.team_rows(PREDATOR).size)
    prey = int(world.team_rows(PREY).size)
    food_remaining = float(np.count_nonzero(world.food_active)) / world.food_total
    phase = 2.0 * np.pi * world.time_of_day
    daylight = 0.5 * (1.0 + float(np.sin(phase)))
    return np.array(
        [
            float(np.sin(phase)),
            float(np.cos(phase)),
            min(world.step / max(world.max_steps, 1), 1.0),
            predators / max_predators,
            prey / max_prey,
            food_remaining,
            daylight,
            world.arena_size / ARENA_SIZE,
        ],
        dtype=np.float32,
    )


def identity_vector(agent: AgentState) -> NDArray[np.float32]:
    """Return the 8-element one-hot of ``agent``'s slot within its own team.

    All zeros when the arena declares no identity channel, which keeps the width fixed
    at :data:`OBS_DIM` for every configuration -- an observation whose *length* depended
    on a config field would make the actor's input width depend on it too.

    The slot comes from ``WorldState.team_slot``, which is resolved once per episode, so
    it is an identity and not a rank among the survivors: predator 2 stays slot 2 after
    predators 0 and 1 have starved. A rank would make this channel mean "how many of us
    are left", which is a fact about the world and is already in the global signals.
    """
    block = np.zeros(IDENTITY_DIM, dtype=np.float32)
    world = agent.world
    if world.identity.visible:
        block[int(world.team_slot[agent.row])] = 1.0
    return block


def repro_vector(agent: AgentState) -> NDArray[np.float32]:
    """Return the 3-element ``[sex, pregnant, gestation progress]`` block.

    All zeros in an arena whose :class:`ReproductionConfig` is not enabled, which keeps
    the width fixed at :data:`OBS_DIM` for every configuration -- the same property
    :func:`identity_vector` has, and for the same reason: an observation whose *length*
    depended on a config field would make the actor's input width depend on it too.

    ``sex`` is the agent's own, on the same signed scale the density block reports a
    neighbour's, so the two readings of the same quantity are directly comparable --
    exactly as a neighbour's health shares self-state index 3's scale.

    ``gestation progress`` is elapsed gestation over ``gestation_steps``, **clipped at
    1.0**, and the clip is a reading rather than a guard: a female whose gestation is
    complete but whose birth has no dormant slot to land in stays pregnant, keeps paying
    ``pregnant_speed_scale``, and retries every step, so a progress pinned at 1.0 is
    what "carrying, ready, and blocked by a full roster" looks like from inside.
    """
    block = np.zeros(REPRO_DIM, dtype=np.float32)
    world = agent.world
    if not world.reproduction.enabled:
        return block
    block[0] = agent.sex
    block[1] = 1.0 if agent.pregnant else 0.0
    block[2] = min(agent.gestation / world.reproduction.gestation_steps, 1.0)
    return block


def global_state_dim(num_agents: int) -> int:
    """Return the centralized state width for a roster of ``num_agents``."""
    return GLOBAL_STATE_PER_AGENT * num_agents + GLOBAL_DIM


def build_global_state(world: WorldState) -> NDArray[np.float32]:
    """Return the centralized state a MAPPO critic consumes.

    Rows follow the full agent roster in world row order -- the same order as
    the environment's ``possible_agents`` -- rather than the living subset, so
    the width is fixed for the whole episode. Each row is
    ``[x, y, vx, vy, alive, is_predator, health, sex, gestation]``, with positions
    normalized by the arena side, velocities by the sprint cap and health by
    ``MAX_HEALTH``. A dead agent zeroes its position and velocity but keeps
    ``is_predator``, so its row retains an identity instead of decaying into an
    anonymous zero block. Its health is zero because it is dead, which is a fact rather
    than a pad. The 8 global signals are appended once at the end.

    A **dormant** roster row -- one no agent has been born into yet -- is written
    bit-identically to a dead one, which is the whole reason reproduction needed no
    third liveness value: ``alive`` is 0, and position, velocity, sex and gestation are
    all zeroed. ``is_predator`` is the one field retained for both, because it describes
    the
    **slot** and not its occupant. The critic's width is the maximum roster rather than
    the live population, so it does not move when anything is born.

    ``health`` is Milestone 3c's. Without it the critic cannot tell an arena in
    which one Prey is at 1 health from one in which it is untouched, so it cannot
    value the state a Predator creates by wounding -- and the advantage the actor
    trains on therefore carries no signal about the mechanic at all.

    Args:
        world: Current simulation state.

    Returns:
        State of shape ``(9 * n_agents + 8,)`` clipped into ``[-1, 1]``.
    """
    count = len(world.agent_ids)
    block = np.zeros((count, GLOBAL_STATE_PER_AGENT), dtype=np.float32)
    if count:
        alive = world.alive
        block[:, 0:2] = world.positions / world.arena_size
        # Each row by its own team's sprint ceiling, the same normalizer the acting
        # agent sees. Column 5 carries ``is_predator``, so a critic that needs to
        # compare two rows' velocities in absolute terms has the scale factor
        # available; normalizing every row by one team's ceiling would instead put the
        # other team's channel permanently off-scale.
        block[:, 2:4] = world.velocities / world.sprint_speed[:, None]
        block[~alive, 0:4] = 0.0
        block[:, 4] = alive
        block[:, 5] = world.is_predator
        block[:, 6] = world.health / MAX_HEALTH
        # Milestone 9. Sex is already on the [-1, 1] scale the clip below wants, and
        # gestation is normalized by its own configured length, so both columns are the
        # same quantities :func:`repro_vector` hands the actor -- one roster row at a
        # time rather than one agent's own.
        block[:, 7] = world.sex
        block[:, 8] = np.minimum(
            world.gestation / max(world.reproduction.gestation_steps, 1), 1.0
        )
        # Both zeroed for a row with nobody in it, the same way position and velocity
        # are, and the reason is the distinction between a slot and its occupant.
        # ``is_predator`` is retained on death because it is a property of the **slot**
        # -- roster structure, immutable for the episode -- while sex and gestation are
        # properties of the **agent** that occupied it. So a dead row reads exactly as a
        # dormant one, which is the invariant that let reproduction be a dormant slot
        # being activated rather than something the critic had to learn about, and a
        # corpse does not go on reporting a pregnancy it can no longer deliver.
        block[~alive, 7:9] = 0.0
    state = np.concatenate([block.reshape(-1), global_signal_vector(world)])
    return np.clip(state, -1.0, 1.0).astype(np.float32)


def build_observation(
    agent_id: str,
    world: WorldState,
    occluders: Occluders | None = None,
    teams: TeamGeometry | None = None,
) -> NDArray[np.float32]:
    """Assemble the full 155-element float32 observation for one agent.

    This is the readable reference implementation.
    :func:`build_observations` is the vectorized path the environment actually
    runs, and ``test_batched_observations_match_the_reference_implementation``
    holds the two together.

    Args:
        agent_id: Key into ``world.agents``.
        world: Current simulation state.
        occluders: Pre-flattened ray geometry; rebuilt here when omitted.
        teams: Pre-stacked team geometry; rebuilt here when omitted.

    Returns:
        Observation of shape ``(155,)`` clipped into ``[-1, 1]``.
    """
    agent = world.agents[agent_id]
    if occluders is None:
        occluders = collect_occluders(world)
    if teams is None:
        teams = collect_team_geometry(world)

    traits = world.traits
    distances, one_hot = cast_rays(
        agent.position,
        agent.orientation,
        occluders,
        exclude_row=occluders.agent_rows.get(agent_id),
        # A Predator's beams are subject to the hiding rule; a Prey's are not, so Prey
        # still see each other while frozen. Predators see each other normally too --
        # only the Prey occluder columns are ever concealed.
        hide_beyond=(
            traits.flush_distance
            if traits.prey_freeze_hiding and agent.is_predator
            else None
        ),
    )
    observation = np.concatenate(
        [
            self_state_vector(agent),
            pack_raycast(distances, one_hot),
            spatial_density_vector(agent, world, teams),
            global_signal_vector(world),
            identity_vector(agent),
            repro_vector(agent),
        ]
    ).astype(np.float32)
    return np.clip(observation, -1.0, 1.0).astype(np.float32)


def _batch_self_state(
    world: WorldState, rows: NDArray[np.int64]
) -> NDArray[np.float32]:
    """Return stacked proprioceptive blocks, shape ``(n_agents, 8)``."""
    block = np.empty((rows.size, SELF_STATE_DIM), dtype=np.float32)
    # Per-row sprint ceiling, not a global one. See :func:`self_state_vector`.
    block[:, 0:2] = world.velocities[rows] / world.sprint_speed[rows, None]
    block[:, 2] = world.stamina[rows] / MAX_STAMINA
    block[:, 3] = world.health[rows] / MAX_HEALTH
    block[:, 4] = world.energy[rows] / MAX_ENERGY
    block[:, 5] = world.cooldown[rows] / STRIKE_COOLDOWN_STEPS
    orientations = world.orientations[rows]
    block[:, 6] = np.sin(orientations)
    block[:, 7] = np.cos(orientations)
    return block


def _batch_raycast(
    rows: NDArray[np.int64],
    positions: NDArray[np.float32],
    orientations: NDArray[np.float32],
    occluders: Occluders,
    hide_beyond: float | None = None,
    observer_hides: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Cast every agent's 16 beams in one pass, shape ``(n_agents, 80)``.

    Mirrors :func:`cast_rays` followed by :func:`pack_raycast`, with the beam
    rotation, intersection and packing broadcast over the agent axis.
    ``observer_hides`` marks the rows the hiding rule applies to -- the Predators --
    and is required whenever ``hide_beyond`` is given.

    Three implementation notes, each worth a large fraction of the step budget
    at a 96 agent population:

    * The beam-vs-centre projection is a batched matrix product, not an
      ``einsum``. It is the same contraction, but ``matmul`` dispatches to BLAS
      while ``einsum`` walks it as a generic loop.
    * Only **half** the beams are projected. 16 beams at 22.5 degree spacing
      means beam ``i + 8`` points exactly opposite beam ``i``, so its projection
      is the negation of beam ``i``'s and its chord -- which depends on the
      projection only through its square -- is identical. The expensive half of
      the intersection, squaring and rooting the chord, is therefore solved once
      for 8 beams and read twice. This is exact, not an approximation.
    * The ``(agents, beams, occluders)`` array is the largest object in the
      environment, of order a megabyte, and this pass is bound by memory
      bandwidth rather than arithmetic. Intermediates are computed with ``out=``
      into two scratch arrays instead of as an expression, so the wide array is
      streamed as few times as possible.
    """
    count = rows.size
    distances = np.ones((count, NUM_BEAMS), dtype=np.float32)
    one_hot = np.zeros((count, NUM_BEAMS, NUM_ENTITY_TYPES), dtype=np.float32)

    if len(occluders):
        half_beams = NUM_BEAMS // 2
        cos_theta = np.cos(orientations)[:, None]
        sin_theta = np.sin(orientations)[:, None]
        beam_x = _BEAM_LOCAL[:half_beams, 0][None, :]
        beam_y = _BEAM_LOCAL[:half_beams, 1][None, :]
        directions = np.stack(
            [
                beam_x * cos_theta - beam_y * sin_theta,
                beam_x * sin_theta + beam_y * cos_theta,
            ],
            axis=2,
        )  # (agents, beams / 2, 2)

        offsets = occluders.centers[None, :, :] - positions[:, None, :]
        projection = directions @ np.swapaxes(offsets, 1, 2)  # (agents, 8, m)
        centre_sq = np.einsum("amd,amd->am", offsets, offsets)[:, None, :]
        # Folded into one small (agents, 1, m) term, so solving the chord only
        # ever touches the wide array in place.
        chord_offset = occluders.radii[None, None, :] ** 2 - centre_sq

        # root holds the half chord squared, then the half chord itself. Shared
        # by each beam and its opposite.
        root = projection * projection
        root += chord_offset
        outside = root < 0.0  # The beam line passes clear of the circle.
        np.maximum(root, 0.0, out=root)
        np.sqrt(root, out=root)

        # Near root of the chord, per beam. The second half of the beam fan runs
        # backwards along the same lines, hence the negated projection.
        near = np.empty((count, NUM_BEAMS, len(occluders)), dtype=np.float32)
        forward, reverse = near[:, :half_beams], near[:, half_beams:]
        np.subtract(projection, root, out=forward)
        np.add(projection, root, out=reverse)
        np.negative(reverse, out=reverse)

        missing = np.empty(near.shape, dtype=bool)
        # A circle behind the beam origin is not a hit; behind the forward beam
        # is in front of its opposite, so the test flips with the beam.
        np.less_equal(projection, 0.0, out=missing[:, :half_beams])
        np.greater_equal(projection, 0.0, out=missing[:, half_beams:])
        missing[:, :half_beams] |= outside
        missing[:, half_beams:] |= outside
        missing |= near > MAX_RAY_RANGE  # Beyond sensor range.
        if hide_beyond is not None and occluders.concealing():
            # Milestone 5's hiding rule, and it is gated twice on purpose: skipped
            # entirely when the trait is off, and skipped again on the steps where no
            # Prey is actually frozen, which is most of them. Inside the guard the
            # (observer, occluder) half is a narrow (agents, 1, m) array and only the
            # distance comparison touches the wide one.
            assert observer_hides is not None, (
                "hide_beyond needs the rows it applies to: the rule is a Predator's, "
                "and applying it to every observer would hide Prey from each other"
            )
            concealed = np.logical_and(
                occluders.hidden[None, None, :], observer_hides[:, None, None]
            )
            beyond = near > hide_beyond
            beyond &= concealed
            missing |= beyond
        np.maximum(near, 0.0, out=near)  # Origin inside the circle.
        np.copyto(near, np.inf, where=missing)

        # An agent is itself an occluder; blank its own column. Dead agents are
        # absent from the geometry and carry column -1, so they are skipped.
        columns = occluders.agent_columns[rows]
        present = np.flatnonzero(columns >= 0)
        near[present, :, columns[present]] = np.inf

        nearest = np.argmin(near, axis=2)
        best = np.take_along_axis(near, nearest[:, :, None], axis=2)[:, :, 0]
        found = np.isfinite(best)
        distances = np.where(found, best / MAX_RAY_RANGE, 1.0).astype(np.float32)
        hit_types = np.where(found, occluders.types[nearest], int(EntityType.EMPTY))
        hit = hit_types > int(EntityType.EMPTY)
        one_hot[hit, hit_types[hit] - 1] = 1.0

    return np.concatenate([distances, one_hot.reshape(count, -1)], axis=1)


def _batch_density(
    world: WorldState,
    rows: NDArray[np.int64],
    positions: NDArray[np.float32],
    orientations: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Rank neighbours for every agent at once, shape ``(n_agents, 48)``.

    Mirrors :func:`spatial_density_vector`, ``[distance, bearing, health, closing,
    crossing, sex]`` per ranked neighbour. One agent x living-agent distance matrix is
    built for the whole population and then read twice through team masks, once for
    allies and once for enemies, rather than assembling four separate team-versus-team
    matrices. At this population size the pass is bound by the number of NumPy calls
    rather than by the arithmetic, so twice the flops in a third of the calls is the
    faster trade.

    Candidates outside the relevant set are pushed to infinity rather than
    compacted away, which keeps the ranking a single fixed-shape sort and makes
    the short-population padding fall out for free: an unfilled slot ranks as
    infinite, fails the finite test and keeps its :data:`_ABSENT_NEIGHBOR` default.

    The motion channels are gathered from the **unmasked** distance matrix rather than
    from ``candidates``: an unfilled slot ranks as infinite there, and dividing an
    offset by an infinite range would put a nan into the arithmetic on the way to being
    masked out. The ranked indices always point at a live agent, so the unmasked gather
    is finite everywhere and the ``finite`` mask still decides what is kept.
    """
    count = rows.size
    block = np.tile(_ABSENT_NEIGHBOR, (count, 2 * NEIGHBORS_PER_TEAM))
    live = np.flatnonzero(world.alive)
    if not live.size:
        return block

    offsets = world.positions[live][None, :, :] - positions[:, None, :]
    distances = np.sqrt(np.einsum("knd,knd->kn", offsets, offsets))
    same_team = world.is_predator[rows][:, None] == world.is_predator[live][None, :]
    # An agent must not rank itself among its own allies.
    not_self = rows[:, None] != live[None, :]
    live_health = world.health[live][None, :] / MAX_HEALTH
    live_sex = world.sex[live][None, :]
    # Relative velocity, neighbour minus observer, per (observer, live agent).
    velocities = world.velocities[rows]
    relative = world.velocities[live][None, :, :] - velocities[:, None, :]
    # The two normalizers, per observer row. An ally pair shares this agent's ceiling;
    # an enemy pair is one of each team, so that sum is the same for every row. Taken
    # from :meth:`TraitConfig.sprint_ceiling` rather than from ``world.sprint_speed``,
    # so this pass and the reference builder divide by the same float rather than by two
    # roundings of it -- the density block is asserted equal between them exactly.
    traits = world.traits
    predator_ceiling = traits.sprint_ceiling(PREDATOR)
    prey_ceiling = traits.sprint_ceiling(PREY)
    own_ceiling = np.where(world.is_predator[rows], predator_ceiling, prey_ceiling)
    normalizers = (
        own_ceiling + own_ceiling,
        np.full(count, predator_ceiling + prey_ceiling, dtype=np.float64),
    )

    for (mask, column_offset), normalizer in zip(
        (
            (same_team & not_self, 0),
            (~same_team, NEIGHBOR_FIELDS * NEIGHBORS_PER_TEAM),
        ),
        normalizers,
    ):
        candidates = np.where(mask, distances, np.inf)
        # Stable, for the reason :func:`_nearest_block` gives at length: a newborn
        # stands exactly on its mother, so exact distance ties are reachable, and the
        # two paths must break them the same way. ``live`` is ascending world rows and
        # the non-candidates are at infinity, so this ties on ascending world row within
        # the team -- the same order the reference builder produces.
        ranked = np.argsort(candidates, axis=1, kind="stable")[:, :NEIGHBORS_PER_TEAM]
        ranked_distances = np.take_along_axis(candidates, ranked, axis=1)
        finite = np.isfinite(ranked_distances)
        ranked_x = np.take_along_axis(offsets[:, :, 0], ranked, axis=1)
        ranked_y = np.take_along_axis(offsets[:, :, 1], ranked, axis=1)
        bearings = np.arctan2(ranked_y, ranked_x) - orientations[:, None]
        bearings = (bearings + np.pi) % (2.0 * np.pi) - np.pi
        ranked_health = np.take_along_axis(
            np.broadcast_to(live_health, distances.shape), ranked, axis=1
        )
        ranked_sex = np.take_along_axis(
            np.broadcast_to(live_sex, distances.shape), ranked, axis=1
        )
        # Same expression order as the reference builder, which is what makes the two
        # paths bit-identical here rather than merely close.
        gap = np.maximum(np.take_along_axis(distances, ranked, axis=1), MIN_SIGHT_LINE)
        sight_x = ranked_x / gap
        sight_y = ranked_y / gap
        relative_x = np.take_along_axis(relative[:, :, 0], ranked, axis=1)
        relative_y = np.take_along_axis(relative[:, :, 1], ranked, axis=1)
        scale = normalizer[:, None]

        slots = column_offset + NEIGHBOR_FIELDS * np.arange(ranked.shape[1])
        block[:, slots] = np.where(
            finite, np.minimum(ranked_distances / ARENA_DIAGONAL, 1.0), 1.0
        )
        block[:, slots + 1] = np.where(finite, bearings / np.pi, 0.0)
        block[:, slots + 2] = np.where(finite, ranked_health, ABSENT_NEIGHBOR_HEALTH)
        block[:, slots + 3] = np.where(
            finite, -(relative_x * sight_x + relative_y * sight_y) / scale, 0.0
        )
        block[:, slots + 4] = np.where(
            finite, (relative_y * sight_x - relative_x * sight_y) / scale, 0.0
        )
        block[:, slots + 5] = np.where(finite, ranked_sex, SEX_NONE)

    return block


def build_observations(
    world: WorldState, agent_ids: Sequence[str]
) -> dict[str, NDArray[np.float32]]:
    """Assemble observations for many agents in a single vectorized pass.

    Equivalent to calling :func:`build_observation` per agent -- which remains
    the readable reference implementation -- but shares one ray-geometry pass
    and one neighbour ranking across the whole population, which is what keeps
    the environment above its throughput target.

    Args:
        world: Current simulation state.
        agent_ids: Agents to observe, in the desired row order.

    Returns:
        Mapping of agent id to a ``(155,)`` float32 observation in ``[-1, 1]``.
    """
    if not agent_ids:
        return {}

    rows = np.fromiter(
        (world.agent_index[agent_id] for agent_id in agent_ids),
        dtype=np.int64,
        count=len(agent_ids),
    )
    positions = world.positions[rows]
    orientations = world.orientations[rows]
    occluders = collect_occluders(world)

    density_start = SELF_STATE_DIM + RAYCAST_DIM
    global_start = density_start + DENSITY_DIM
    assert global_start + GLOBAL_DIM == IDENTITY_START, (
        "the identity block does not start where the global signals end, so one of "
        f"the two is writing over the other: {global_start + GLOBAL_DIM} against "
        f"{IDENTITY_START}"
    )
    assert IDENTITY_START + IDENTITY_DIM == REPRO_START, (
        "the reproduction block does not start where the identity one-hot ends, so one "
        f"of the two is writing over the other: {IDENTITY_START + IDENTITY_DIM} "
        f"against {REPRO_START}"
    )
    assert REPRO_START + REPRO_DIM == OBS_DIM, (
        "the reproduction block is not the last block in the vector, so either it "
        f"overruns or something after it is never written: {REPRO_START + REPRO_DIM} "
        f"against {OBS_DIM}"
    )

    traits = world.traits
    block = np.empty((rows.size, OBS_DIM), dtype=np.float32)
    block[:, 0:SELF_STATE_DIM] = _batch_self_state(world, rows)
    block[:, SELF_STATE_DIM:density_start] = _batch_raycast(
        rows,
        positions,
        orientations,
        occluders,
        hide_beyond=traits.flush_distance if traits.prey_freeze_hiding else None,
        observer_hides=world.is_predator[rows],
    )
    block[:, density_start:global_start] = _batch_density(
        world, rows, positions, orientations
    )
    block[:, global_start:IDENTITY_START] = global_signal_vector(world)
    # One scatter for the whole population rather than a row loop, and zeros when the
    # arena declares no identity channel. ``team_slot`` is a world row index into the
    # roster of that row's own team, so this writes exactly one 1.0 per row and the
    # Prey team's slot 3 lands in the same column as the Predator team's -- the block
    # is "which member of my team am I", not "which agent in the roster am I", and a
    # roster-wide one-hot would need 12 floats to say less.
    block[:, IDENTITY_START:REPRO_START] = 0.0
    if world.identity.visible:
        columns = IDENTITY_START + world.team_slot[rows]
        block[np.arange(rows.size), columns] = 1.0
    # Milestone 9's three proprioceptive floats, mirroring :func:`repro_vector`. Zeroed
    # wholesale when the arena declares no reproduction, which is the same reading an
    # absent neighbour's sex field gives.
    block[:, REPRO_START:] = 0.0
    if world.reproduction.enabled:
        block[:, REPRO_START] = world.sex[rows]
        block[:, REPRO_START + 1] = world.pregnant[rows]
        block[:, REPRO_START + 2] = np.minimum(
            world.gestation[rows] / world.reproduction.gestation_steps, 1.0
        )
    np.clip(block, -1.0, 1.0, out=block)
    return {agent_id: block[row].copy() for row, agent_id in enumerate(agent_ids)}
