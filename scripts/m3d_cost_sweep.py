"""Train a one-field-at-a-time sweep, one subprocess per run.

Written for Milestone 3d's swing-price sweep and generalized to any dial in the
tuning map, because the property worth
keeping is not the price: it is that **exactly the named fields differ from
``configs/default.yaml`` and nothing else does**, asserted by round-tripping the
generated YAML through :class:`TrainerConfig` rather than maintained by hand
across a directory of near-duplicate files. A sweep that varies two things by
accident is uninterpretable, and hand-authored near-duplicates is how that
happens.

**Milestone 3d, the swing price.** Two explanations for why packs do not form were
undistinguished at the end of Milestone 3c: Predators cannot aim well enough for
coordination to pay, or a swing is free so there is no reason to gate the trigger.
Making the strike easier to land raises the hit rate under either one; **charging
for the swing separates them**, which is what that sweep does and the only thing it
does.

**The price levels are fractions of a measured quantity, not of a guess.** The
expected energy return of one *attempt* is ``capture_energy * kills / attempts``:
over 12 held-out layouts x 3 seeds of ``runs/m3c_sight`` that is
70.0 * 6.083 / 156.917 = **2.71 energy** (per seed 3.92 / 1.52 / 2.54). The
denominator is attempts and the numerator is kills, so a swing that wounds a Prey
which never dies is paid for and earns nothing -- which is why 2.71 is below the 3.3
obtained by dividing ``capture_energy`` by ``strikes per victim``. Price a swing at
or above it and swinging is net-negative in energy, so Predators simply stop and the
level measures nothing.

**2.71 is itself an overstatement, and the levels are quoted against it anyway
because that is what they were chosen from.** A fifth of nominal capture energy is
never banked: the payout is capped at ``MAX_ENERGY`` and 38 of 88 credited
capture-steps hit the cap, so the realized return is 2.16-2.17 energy per attempt.
See ``REALIZED_SWING_VALUE`` and ``scripts/m3d_swing_value.py``, which measures both.

* ``0.0`` -- the control. At zero price the affordability test is ``energy >= 0.0``,
  which every living row satisfies, so this arm is the pre-3d arena bit for bit and
  must reproduce ``runs/m3c_sight`` exactly rather than merely within seed noise.
* ``0.9`` -- 33% of the measured expected return.
* ``2.0`` -- 74% of it, approaching but below. Stated plainly: 2.0 is **above**
  seed 1's own measured expected return of 1.52, so on that seed alone a swing is
  net-negative at this level.
* ``4.0`` -- 148% of it, deliberately past the point where swinging pays. Not one
  of the three levels the comparison needs; it is here to show what the
  degenerate regime looks like, because "attempts fell" means nothing without a
  level where they were supposed to fall.

**The tuning map, every other dial.** :data:`PARAMETERS` holds one
:class:`Parameter` per dial with the levels it runs at, and each one includes the
committed default as a level so the map has a middle. That level is **not
retrained**: it is ``configs/default.yaml`` itself, which is already trained for 80
iterations x 3 seeds as :data:`REFERENCE_ARM`, and re-running it would spend a
quarter of the night reproducing a number this project has already asserted to be
bit-identical (``scripts/m3d_control_check.py``). The saving is what makes a
four-parameter map fit in one night; :func:`check_reference_arm` is the assertion
that the reuse is legitimate.

Run: ``python -m scripts.m3d_cost_sweep`` for the price sweep, or
``python -m scripts.m3d_cost_sweep --parameter damage`` for one map parameter.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

from src.algorithms.mappo import TrainerConfig
from src.envs.observation import MAX_SPEED

BASE_CONFIG = Path("configs/default.yaml")
# Every block of a config, derived from :class:`TrainerConfig` rather than listed, so
# a section added to the trainer cannot fall out of the "moved exactly these fields"
# assertion below by being forgotten here. It was a hand-written tuple of four until
# Milestone 5 added a fifth.
CONFIG_BLOCKS = tuple(entry.name for entry in fields(TrainerConfig))
# Nominal energy per resolved strike -- ``capture_energy * kills / attempts`` on the
# control arm. The levels below were chosen as fractions of this, so it stays as the
# figure they are quoted against even though it is not the last word.
MEASURED_SWING_VALUE = 2.71
# What a swing is actually worth, and it is lower again: ``_apply_damage`` credits
# ``min(MAX_ENERGY, energy + capture_energy * share)``, so a Predator that kills near
# full loses the overflow. Measured by ``scripts/m3d_swing_value.py``, 38 of 88
# credited capture-steps end at exactly MAX_ENERGY and only 79.6-80.1% of nominal
# capture energy is ever banked, which puts the realized return at 2.160-2.174
# energy per attempt (per seed 3.11 / 1.32 / 1.95). Against this figure the levels
# are 41%, 92% and 184% rather than 33%, 74% and 148% -- so the "approaching but
# below" level is nearer the boundary than it was meant to be, and that is stated
# rather than smoothed over.
REALIZED_SWING_VALUE = 2.17
LEVELS = (0.0, 0.9, 2.0, 4.0)
SEEDS = (0, 1, 2)
# Milestone 3c's own run length, so the control arm is comparable to it at all --
# and, for the tuning map, so every arm is comparable to REFERENCE_ARM.
ITERATIONS = 80
CONFIG_DIR = Path("runs/m3d_cost_configs")
MAP_CONFIG_DIR = Path("runs/tune_configs")
LOG_DIR = Path("runs/_logs")
# The committed default, already trained at ITERATIONS x SEEDS. Every map parameter
# includes the default as one of its levels and reuses this rather than retraining
# it; see :func:`check_reference_arm`.
REFERENCE_ARM = "runs/m3d_cost_c000"


@dataclass(frozen=True)
class Parameter:
    """One dial, the fields it moves, and the levels the map runs it at.

    ``fields_moved`` is a tuple because two of the map's dials are not single
    numbers: prey survivability is ``num_food`` against ``food_respawn_steps``, and
    sweeping either alone measures the pair badly -- food throughput scales with the
    count and inversely with the delay, so the two have to move together along one
    axis or the level is not "scarce" or "abundant" in any useful sense. Every level
    supplies one value per field, in order.
    """

    key: str
    fields_moved: tuple[tuple[str, str], ...]
    abbreviations: tuple[str, ...]
    levels: tuple[tuple[float, ...], ...]
    # Index into ``levels`` of the committed default. Reused from REFERENCE_ARM
    # rather than retrained.
    default_index: int
    summary: str
    # Where this parameter's arms live, given a level tag. Overridden by the swing
    # price, whose arms were trained under Milestone 3d's own naming and are read
    # here rather than reproduced, and by Milestone 4, which is an experiment rather
    # than a map entry and names its arms accordingly.
    run_template: str = "runs/tune_{key}_{tag}"
    # The trainer's ``--experiment``, which decides the directory it writes to. It
    # has to agree with ``run_template`` or a sweep trains arms the report cannot
    # find; ``test_every_parameter_trains_into_the_directory_it_reports_from``
    # asserts the two compose to the same path.
    experiment_template: str = "tune_{key}_{tag}"
    # Level tags that are controls rather than points on this dial's axis. The
    # adjacent-level and end-to-end direction tests skip them: Milestone 4's
    # ``naive400`` shares an episode length with ``t400`` and differs only in whether
    # the metabolic clock was rescaled, so it sits beside the axis rather than on it
    # and a "t600 -> naive400" verdict would be arithmetic nonsense.
    off_chain: tuple[str, ...] = ()
    # Per-level directory tags, for a parameter whose arms already exist under names
    # the generated tags would not match. Same length and order as ``levels``.
    tags: tuple[str, ...] | None = None
    # Whether this sweep may be trained. False for the swing price: re-running it
    # would spend three quarters of an hour reproducing a result that is already
    # measured and on disk, and the map only cites it.
    retrain: bool = True
    # Whether the committed default's level may be READ from :data:`REFERENCE_ARM`
    # instead of trained. True for every tuning-map dial, where the default level is a
    # config value and the already-trained reference arm is that configuration exactly.
    #
    # False for Milestone 6, and the reason is not a preference. Its treatment is the
    # **observation width** rather than a config field: the neighbour block gains two
    # motion channels, which makes every 120-wide checkpoint unloadable, the reference
    # arm's included. So the default-arena arm has to be trained again at the new width
    # -- it is the same arena and a different observation -- and reusing the reference
    # run for it would compare a policy that cannot read a teammate's motion with
    # itself. The reference arm is still asserted, still not retrained, and still the
    # level M6's own reference figures come from; it is read through
    # ``scripts/m6_frozen_m5.py``, which was measured while it could still be loaded.
    reuse_default: bool = True

    def tag(self, values: tuple[float, ...]) -> str:
        """Return one level's run-directory suffix, e.g. ``(34.0,)`` -> ``d34``."""
        if self.tags is not None:
            return self.tags[self.levels.index(tuple(values))]
        return "_".join(
            f"{abbreviation}{value:g}"
            for abbreviation, value in zip(self.abbreviations, values)
        )

    def run_dir(self, values: tuple[float, ...]) -> str:
        """Return the run directory for one level, default levels included."""
        if self.reuse_default and self.is_default(values):
            return REFERENCE_ARM
        return self.run_template.format(key=self.key, tag=self.tag(values))

    def experiment(self, values: tuple[float, ...]) -> str:
        """Return the trainer's experiment name for one level."""
        return self.experiment_template.format(key=self.key, tag=self.tag(values))

    def on_axis(self, values: tuple[float, ...]) -> bool:
        """Return whether this level is a point on the dial rather than a control."""
        return self.tag(values) not in self.off_chain

    def is_default(self, values: tuple[float, ...]) -> bool:
        """Return whether ``values`` is the committed default's level."""
        return tuple(values) == tuple(self.levels[self.default_index])


HARE_PREY_RATIO = 1.25
# Milestone 5's speed pair, and the levels are placed rather than picked. The design
# calls for prey 1.25x predator and the ratio is kept exactly; where the pair SITS is
# a measured correction. ``core_env.DRAG_LIMITED_SPEED`` is 16.0 m/s -- the fixed point
# of the thrust/drag integrator -- so any ceiling above it buys nothing, and the
# shipped 12.0/19.2 pair already has an unreachable sprint half. At 8.0 and 10.0 both
# teams' sprint ceilings (12.8 and 16.0) are at or below the drag limit, so the 1.25x
# ratio is realized in the sprint regime as well as in cruise, which is the regime a
# chase happens in. At a literal 12.0/15.0 both sprint ceilings (19.2 and
# 24.0) are unreachable and both teams top out at 16.0: the asymmetry would be exactly
# zero. Measured and printed by ``scripts/m5_hare_report.py``.
#
# The cost is stated rather than hidden: the Prey team's achievable top speed is
# unchanged from the reference at 16.0, and the entire asymmetry is the Predator team
# losing 16.0 -> 12.8. Only one team's locomotion moved, which is the cleanest
# attribution available, and the per-arm uniform-random control is what separates
# "Predators are slower" from "Predators coordinate".
HARE_PREDATOR_SPEED = 8.0
HARE_PREY_SPEED = HARE_PREDATOR_SPEED * HARE_PREY_RATIO


PARAMETERS = {
    # Strikes per kill, therefore Predator income. 100 health, so 34 needs three
    # landed strikes, 51 and 65 need two, and 101 kills a healthy Prey outright --
    # which is deliberately the Milestone 3a regime, included to show what the
    # damage mechanic bought rather than assumed.
    #
    # 51 and 65 both cost two strikes and are not the same level. A lone attacker
    # lands one strike every STRIKE_COOLDOWN_STEPS = 10 decision steps while healing
    # is withheld for health_regen_delay = 20, so under sustained attack no Prey
    # heals anything at either setting. The difference is what a Prey that *breaks
    # contact* gets back: at 51 it must recover 2 health to survive the second
    # strike, which is 0.7 s of regeneration past the delay; at 65 it must recover
    # 30, which is 10 s -- half an episode. So 51 makes a wound survivable and 65
    # makes it a sentence, and that is the mechanism the knee should appear on.
    "damage": Parameter(
        key="damage",
        fields_moved=(("metabolism", "strike_damage"),),
        abbreviations=("d",),
        levels=((34.0,), (51.0,), (65.0,), (101.0,)),
        default_index=2,
        summary="strike_damage: strikes per kill, and whether a wound heals off",
    ),
    # Predator break-even in kills, which is the quantity Milestone 3a got wrong.
    # A moving Predator burns base_drain + move_drain = 9.5/s over a 20 s episode,
    # i.e. 190 against a starting 100, so it must eat 90: break-even is
    # 90 / capture_energy kills against a per-capita Prey supply of 8/4 = 2.
    # That is 2.25 kills at 40, 1.29 at 70, 0.90 at 100 and 0.64 at 140 -- so 40
    # sits *past* the knife-edge (break-even above the whole per-capita supply,
    # which is the arithmetic that killed half the M3a roster by construction) and
    # the edge itself is at capture_energy 45. The level exists to show what being
    # past it looks like now.
    "capture": Parameter(
        key="capture",
        fields_moved=(("metabolism", "capture_energy"),),
        abbreviations=("e",),
        levels=((40.0,), (70.0,), (100.0,), (140.0,)),
        default_index=1,
        summary="capture_energy: how many kills a Predator must land to break even",
    ),
    # Prey survivability, swept as a pair along one axis. Throughput scales with the
    # node count and inversely with the respawn delay, so count/delay is the axis:
    # 0.15 at 6/40, 0.56 at 14/25, 1.11 at 20/18 and 2.33 at 28/12, a 15x range.
    # For scale, Milestone 3b's 18/20 = 0.90 already fed the Prey team 2.05x its own
    # requirement; 6/40 is a quarter of the shipped setting.
    "food": Parameter(
        key="food",
        fields_moved=(
            ("env", "num_food"),
            ("metabolism", "food_respawn_steps"),
        ),
        abbreviations=("n", "r"),
        levels=((6, 40), (14, 25), (20, 18), (28, 12)),
        default_index=1,
        summary="num_food / food_respawn_steps: how much of an episode Prey can eat",
    ),
    # The metabolic clock, against a 20 second episode. An agent that never eats
    # dies at 100 / (base_drain + move_drain) seconds: 18.2 s at 4.0 (91% of the
    # episode), 10.5 s at 8.0 (53%), 7.4 s at 12.0 (37%) and 5.7 s at 16.0 (29%).
    # It therefore sets how much of an episode is available for anything at all.
    #
    # It also moves the Predator break-even that ``capture`` sweeps directly, and
    # the two upper levels are past it: a Predator must eat
    # (base_drain + move_drain) * 20 - 100 energy, i.e. 10 / 90 / 170 / 250, which at
    # capture_energy 70 is 0.14 / 1.29 / 2.43 / 3.57 kills against a per-capita Prey
    # supply of 8/4 = 2.
    #
    # The arithmetic edge has two coordinates, and each is right under its own
    # convention. Break-even at exactly the whole per-capita supply of 2 kills sits at
    # base_drain 10.5 counting the nominal 70 per kill, and at base_drain 9.07
    # counting the 55.7 a kill is measured to actually bank -- only ~80% of
    # nominal capture energy is ever credited, the rest lost to MAX_ENERGY
    # (``scripts/m3d_swing_value.py``, and REALIZED_SWING_VALUE above). 9.07 is the
    # one the ecosystem obeys and the one the tuning map quotes; both fall
    # between the default and the next level up, so b12 and b16 are past the edge on
    # either convention and b8 is below it on both.
    "drain": Parameter(
        key="drain",
        fields_moved=(("metabolism", "base_drain"),),
        abbreviations=("b",),
        levels=((4.0,), (8.0,), (12.0,), (16.0,)),
        default_index=1,
        summary="base_drain: how much of a 20 second episode is available at all",
    ),
    # Milestone 3d's swing price, already measured. Listed so the map can read it in
    # the same units and print it through the same instrument as every other dial --
    # ``runs/m3d_cost_c000`` is both this parameter's default level and the reference
    # arm, which is not a coincidence: the price sweep's control *is* the default.
    # ``retrain=False`` because these nine arms are already trained and on disk.
    "price": Parameter(
        key="price",
        fields_moved=(("metabolism", "strike_energy_cost"),),
        abbreviations=("c",),
        levels=((0.0,), (0.9,), (2.0,), (4.0,)),
        default_index=0,
        summary="strike_energy_cost: what a swing costs (M3d, cited not redone)",
        run_template="runs/m3d_cost_{tag}",
        experiment_template="m3d_cost_{tag}",
        tags=("c000", "c090", "c200", "c400"),
        retrain=False,
    ),
    # Milestone 4, and it is an experiment rather than a map dial: does coordination
    # need TIME? Three seeds, five arms.
    #
    # **Naive lengthening tests nothing, and the reason is arithmetic.** The
    # metabolic clock is set against a 20 second episode. A Predator that moves
    # throughout must earn ``(base_drain + move_drain) * seconds - 100`` energy: 90 at
    # the default, which is 1.62 kills against the 55.7 a kill is measured to bank
    # and a per-capita Prey supply of exactly 2. Double the episode at the same rates
    # and the requirement doubles-and-then-some to 280 energy, i.e. **5.03 kills**
    # against a supply of 2 -- which is **past** the worst level of the ``drain`` dial
    # above: 16.0 needed 4.49 kills and left 0.000 of 4 Predators alive with zero
    # variance across three seeds, and this asks for 5.03. Everything starves and the
    # arm says nothing about time.
    #
    # So the energy task is held constant and only the number of decisions moves.
    # Solving ``(base_drain + 1.5) * seconds = 190`` for each length gives the
    # ``base_drain`` beside it, and the requirement stays 90.00 +- 0.02 energy at
    # every arm -- the residual is the third decimal place of ``base_drain`` and is
    # 0.02% of the requirement. Verified in the arena rather than asserted: the
    # measured drain of a moving Predator is 0.95000 / 0.63329 / 0.47500 / 0.31670
    # energy per decision step against a predicted 0.95000 / 0.63330 / 0.47500 /
    # 0.31670, and ``test_the_energy_task_is_held_constant_across_the_arms`` pins it.
    #
    # **The ceiling is 633 steps and it is a guard, not a preference.**
    # ``base_drain`` = 190/seconds - 1.5 falls to ``rest_regen`` = 1.5 at 63.33
    # simulated seconds, and ``MetabolismConfig.__post_init__`` refuses
    # ``rest_regen >= base_drain`` because resting must never be a net gain. 633 steps
    # is the last legal length (1.50158); 634 gives 1.49685 and is refused, as is the
    # 0.875 an 800 step episode would need. Lowering ``rest_regen`` to get past it
    # would delete the design property being protected, so the ceiling is reported
    # instead.
    #
    # **What is NOT held constant, stated because a null result depends on it.**
    # Matching the *moving* cost inverts the *idling* one: a Predator that stands
    # still burns ``base_drain - rest_regen`` per second, i.e. 130 energy over the
    # default episode against 100 in hand, but only 70 at 400 steps and 10 at 600.
    # Measured end to end in the arena: a Predator commanded to stand still for the
    # whole episode starves at step 187 of 200, and **survives to truncation at 300,
    # 400 and 600 steps** with 0.01 / 30.00 / 89.97 energy left. No pair of the
    # permitted dials can hold both costs constant -- doing so at 600 steps needs
    # ``rest_regen`` = -0.5 -- so the arms buy the Predator team a survivable idle
    # strategy that the default does not have, and the report measures whether they
    # take it (stalled fraction, speed, starvations) rather than assuming they do not.
    #
    # ``episodes_per_iteration`` moves as the third field, and it is the training
    # budget rather than a treatment: steps per iteration is
    # ``episodes_per_iteration x max_cycles``, so tripling the episode would
    # otherwise triple the data each of the 80 policy updates sees. See
    # ``scripts/m4_time_report.py`` for the residual mismatch and its direction.
    #
    # ``naive400`` is the control on this comment's own arithmetic: 400 steps at the
    # UNRESCALED default ``base_drain``, which demands 280 energy. It is trained first
    # and it must starve. If it does not, the arithmetic above is wrong and every
    # energy-matched arm is mis-specified.
    "time": Parameter(
        key="time",
        fields_moved=(
            ("env", "max_cycles"),
            ("metabolism", "base_drain"),
            ("training", "episodes_per_iteration"),
        ),
        abbreviations=("t", "b", "e"),
        levels=(
            (200, 8.000, 5),
            (300, 4.833, 3),
            (400, 3.250, 2),
            (600, 1.667, 2),
            (400, 8.000, 2),
        ),
        default_index=0,
        summary="max_cycles: how many decisions a Predator gets, energy task held",
        run_template="runs/m4_time_{tag}",
        experiment_template="m4_time_{tag}",
        tags=("t200", "t300", "t400", "t600", "naive400"),
        off_chain=("naive400",),
    ),
    # Milestone 5, and an experiment rather than a map dial: does coordination appear
    # once acting ALONE stops working? Four traits have been built and none produced
    # packing, and the reason is the same every time -- a lone Predator can catch a
    # Prey in open ground, so every coordination mechanism so far was added on top of
    # a solved solo problem.
    #
    # Two traits, STAGED, because building both at once repeats the M3b failure of
    # moving three things and being unable to attribute the outcome:
    #
    # * ``fast``     -- Prey ceiling 1.25x the Predator's, no hiding. Does making solo
    #                   hunting fail produce coordination?
    # * ``fasthide`` -- both. Does hiding add anything on top of speed?
    # * ``hide``     -- hiding at the shared ceiling. Isolates hiding from speed, and
    #                   without it ``fasthide`` is uninterpretable. Off the axis: it
    #                   differs from ``fasthide`` in the SPEED field, so an
    #                   adjacent-level verdict against it would be reading one change
    #                   as another.
    #
    # ``flush_distance`` is not a swept field. It holds its default of 10.0 m in every
    # arm, so the two hiding arms differ from their speed-matched partners in exactly
    # one boolean.
    #
    # **What the discriminator is, written before the runs.** Making solo hunting fail
    # lowers the kill RATE -- that is the treatment working, not failing -- so kills per
    # episode is the wrong reading and would look like a regression. Coordination is
    # supported only if the share of kills that are joint rises against this arm's own
    # uniform-random control, with the direction agreeing across all three seeds. And
    # an arm that kills almost nothing computes that share over a handful of victims:
    # under ~20 pooled it is called degenerate rather than reported as a ratio. See
    # ``scripts/m5_hare_report.py``, which refuses to print a ratio it cannot support.
    "hare": Parameter(
        key="hare",
        fields_moved=(
            ("traits", "predator_max_speed"),
            ("traits", "prey_max_speed"),
            ("traits", "prey_freeze_hiding"),
        ),
        abbreviations=("p", "y", "h"),
        levels=(
            (MAX_SPEED, MAX_SPEED, False),
            (HARE_PREDATOR_SPEED, HARE_PREY_SPEED, False),
            (HARE_PREDATOR_SPEED, HARE_PREY_SPEED, True),
            (MAX_SPEED, MAX_SPEED, True),
        ),
        default_index=0,
        summary="traits: prey faster than predators, and a hare-style freeze to hide",
        run_template="runs/m5_hare_{tag}",
        experiment_template="m5_hare_{tag}",
        tags=("ref", "fast", "fasthide", "hide"),
        off_chain=("hide",),
    ),
    # Milestone 6, and an experiment rather than a map dial: can Predators coordinate
    # once they can read where a teammate is GOING?
    # A neighbour slot carried ``[distance, bearing, health]`` -- a still photograph --
    # while the centralized critic has held ``[x, y, vx, vy, alive, is_predator,
    # health]`` since Milestone 3c. Both readings are verified in the arena by
    # ``scripts/m6_intent_report.premise`` rather than assumed, because the last two
    # milestones each started from a premise that turned out to be false.
    #
    # **The treatment is not in this table.** It is the observation width -- five fields
    # per neighbour instead of three -- so no field of ``fields_moved`` distinguishes an
    # intent arm from its Milestone 5 partner. What the swept fields do is hold the
    # arena
    # constant against the arm each one is compared with:
    #
    # * ``intent``      -- the committed default arena, so the only difference from
    #                      ``runs/m3d_cost_c000`` is that a Predator can see motion.
    # * ``intent_fast`` -- Milestone 5's speed pair, so the only difference from
    #                      ``runs/m5_hare_fast`` is the same thing, measured where solo
    #                      hunting is hardest.
    #
    # ``reuse_default`` is False because of that: the default-arena level cannot be read
    # off the reference arm, whose 120-wide weights this build refuses by name. Its
    # figures come from ``scripts/m6_frozen_m5.py``, measured before the width changed.
    "intent": Parameter(
        key="intent",
        fields_moved=(
            ("traits", "predator_max_speed"),
            ("traits", "prey_max_speed"),
        ),
        abbreviations=("p", "y"),
        levels=(
            (MAX_SPEED, MAX_SPEED),
            (HARE_PREDATOR_SPEED, HARE_PREY_SPEED),
        ),
        default_index=0,
        summary="neighbour motion: what a Predator reads about a teammate's heading",
        run_template="runs/m6_{tag}",
        experiment_template="m6_{tag}",
        tags=("intent", "intent_fast"),
        reuse_default=False,
    ),
    # Milestone 7, and an experiment rather than a map dial: does coordination appear
    # once a pack kill FEEDS THE PACK? Seven
    # mechanisms have failed, and what they share is arithmetic rather than
    # information: a kill takes two strikes at a 10 step cooldown, so two Predators on
    # one Prey kill about twice as fast as one alone -- and a reward split by damage
    # dealt pays each of them half a capture for it. **Half of twice as fast is exactly
    # neutral**, so there was never a gradient toward packing, which is why Milestone 6
    # measured encirclement BELOW its own random control.
    #
    # Undivided credit inverts that: every contributor takes the full CAPTURE_REWARD,
    # so two Predators on one Prey each earn a whole capture in half the time -- twice
    # the rate of splitting up, and superlinear for the reason cooperative hunting pays
    # in nature. Four wolves on an elk do not each get a quarter of a meal.
    #
    # ``split`` is the committed default and the reference level: the damage-weighted
    # rule every earlier arm trained under. It is **not retrained** -- it resolves to
    # REFERENCE_ARM, which check_reference_arm asserts is configs/default.yaml -- and
    # those weights are 120 floats wide, so they cannot be loaded in a 136-wide build
    # at all. **The reference COLUMN of the Milestone 7 report is therefore
    # ``runs/m6_intent``**, the M6 default-arena arm: same 136-wide observation, same
    # arena, same 80 iterations x 3 seeds, and no carcass block, so it replays under
    # the split rule exactly as itself. One variable. See scripts/m7_carcass_report.py,
    # which says so in its own output rather than leaving it to a comment here.
    #
    # ``carcass_lean`` is not a weaker treatment; it is the control that separates the
    # two halves of the change. It pays undivided credit while feeding contributors
    # exactly what the old rule fed them, so ``carcass`` -> ``carcass_lean`` isolates
    # the energy question and ``m6_intent`` -> ``carcass_lean`` isolates the reward
    # question with energy held bit-identical. It is off the axis for that reason: it
    # differs from ``carcass`` in the energy field, so an adjacent-level verdict
    # between them would read one change as the other.
    "carcass": Parameter(
        key="carcass",
        fields_moved=(
            ("carcass", "undivided_capture_credit"),
            ("carcass", "carcass_share"),
        ),
        abbreviations=("u", "s"),
        levels=(
            (False, 0.0),
            (True, 1.0),
            (True, 0.0),
        ),
        default_index=0,
        summary="undivided capture credit, and how much of a carcass it feeds",
        run_template="runs/m7_{tag}",
        experiment_template="m7_{tag}",
        tags=("split", "carcass", "carcass_lean"),
        off_chain=("carcass_lean",),
    ),
    # Milestone 8, and the last coordination experiment: can four Predators hold
    # different roles once they can tell themselves apart? Nine mechanisms have failed
    # and every one of them changed the world rather than the agents. What none
    # touched is that
    # ``MAPPOTrainer`` keeps one actor per TEAM, so all four Predators are the same
    # function of their own observation and cannot be a chaser and a blocker in the same
    # moment. An 8-wide one-hot of the agent's own slot gives the shared network
    # something to condition on, which is the cheap version of the test; separate
    # networks is the expensive one, and a null result there would be ambiguous between
    # "not the answer" and "a quarter of the data each".
    #
    # **The treatment is the observation width again**, as in Milestone 6, so the arms
    # are distinguished from their baselines by a field the registry cannot express as a
    # difference: both levels below carry ``identity.visible = True``. What the swept
    # fields do is hold the CARCASS RULE constant against the arm each level is compared
    # with:
    #
    # * ``identity``         -- the shipped default arena, so the only difference from
    #                           ``runs/m6_intent`` is that a Predator knows which
    #                           Predator it is.
    # * ``identity_carcass`` -- ``carcass_lean``'s undivided credit with the old energy
    #                           arithmetic, so the only difference from
    #                           ``runs/m7_carcass_lean`` is the same thing, measured on
    #                           the one rule whose pack advantage is real (2.00x at the
    #                           margin) and where differentiation therefore has
    #                           something to pay for.
    #
    # ``reuse_default`` is False for Milestone 6's reason: the default-arena level
    # cannot be read off a reference arm whose weights are the wrong width. Its figures
    # come from ``scripts/m8_frozen_m7.py``, measured before the width moved.
    #
    # ``identity_carcass`` is off the axis because it differs from ``identity`` in the
    # carcass fields, so an adjacent-level verdict between the two would read a change
    # in the reward rule as a change in identity.
    "identity": Parameter(
        key="identity",
        fields_moved=(
            ("identity", "visible"),
            ("carcass", "undivided_capture_credit"),
            ("carcass", "carcass_share"),
        ),
        abbreviations=("i", "u", "s"),
        levels=(
            (True, False, 0.0),
            (True, True, 0.0),
        ),
        default_index=0,
        summary="an identity one-hot: whether a Predator knows which Predator it is",
        run_template="runs/m8_{tag}",
        experiment_template="m8_{tag}",
        tags=("identity", "identity_carcass"),
        off_chain=("identity_carcass",),
        reuse_default=False,
    ),
}


def level_tag(cost: float) -> str:
    """Return the run-directory suffix for one price, e.g. ``0.9`` -> ``c090``."""
    return f"c{round(cost * 100):03d}"


def write_override(
    fields_moved: tuple[tuple[str, str], ...],
    values: tuple[float | int | str, ...],
    path: Path,
    base: Path = BASE_CONFIG,
) -> Path:
    """Write ``base`` with only ``fields_moved`` changed, and prove it.

    The assertions are the point of generating the file rather than authoring a
    directory of them: a sweep that varies two things by accident is
    uninterpretable, and hand-maintained near-duplicates is how that happens. The
    check is on the whole :class:`TrainerConfig` -- all four blocks -- against the
    base config with exactly these fields replaced, so an edit that lands in the
    wrong block, or a YAML key the loader silently ignores, fails here rather than
    three hours later in a table.

    Args:
        fields_moved: ``(block, field)`` pairs, aligned with ``values``.
        values: The replacement values, one per pair.
        path: Where to write the generated config.
        base: The config to start from. ``configs/default.yaml`` by default, which is
            what every sweep in this file uses. Stage C passes the Milestone 9 stage
            configs instead, because the arm it generates is a **scaling of those** --
            starting from the default would mean naming all sixteen reproduction and
            identity fields as "moved", and the assertion below would then prove that
            twenty-three fields differ from the shipped default rather than that seven
            differ from the arm this one is a rescaling of. Which base is asserted
            against is the whole content of "one variable apart", so it is a parameter
            rather than a constant.

            Every caller reads a file this project has committed and **none of them
            writes one**: the base is opened for reading only, here and nowhere else.

    Returns:
        ``path``, so a caller can pass the result straight to the trainer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(base.read_text(encoding="utf-8"))
    edits: dict[str, dict[str, float | int | str]] = {}
    for (block, field), value in zip(fields_moved, values):
        # ``setdefault``, because a block the base config does not carry is legitimate:
        # ``configs/default.yaml`` has no ``traits:`` section and must not gain one --
        # the committed default is the arena every previous figure was measured in, and
        # the absence of the block IS that arena. See TrainerConfig's docstring.
        raw.setdefault(block, {})[field] = value
        edits.setdefault(block, {})[field] = value
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    loaded = TrainerConfig.load(base)
    made = TrainerConfig.load(path)
    for block in CONFIG_BLOCKS:
        expected = getattr(loaded, block)
        if block in edits:
            expected = replace(expected, **edits[block])
        moved = sorted(edits.get(block, {}))
        assert getattr(made, block) == expected, (
            f"{path} moved something in the '{block}' block other than "
            f"{moved or 'nothing'} relative to {base}: wrote {getattr(made, block)}, "
            f"expected {expected}"
        )
    return path


def write_config(cost: float) -> Path:
    """Write the M3d price sweep's config for one swing price."""
    return write_override(
        (("metabolism", "strike_energy_cost"),),
        (cost,),
        CONFIG_DIR / f"{level_tag(cost)}.yaml",
    )


def check_reference_arm() -> None:
    """Assert :data:`REFERENCE_ARM` is the committed default, so reusing it is honest.

    Every map parameter includes the default as a level and takes it from a run
    trained three weeks of compute ago under another milestone's name. That is only
    legitimate if the run is ``configs/default.yaml``, so it is checked rather than
    remembered: the three fields the command line is *supposed* to set --
    experiment, seed and iteration count -- are excluded, and every other field in
    all four blocks must match today's default file exactly. ``iterations`` is
    excluded because the default file says 20 and this sweep trains 80; the map's
    comparability requirement is that every arm ran :data:`ITERATIONS`, which is
    asserted here against the reference run's own record.
    """
    from src.visualization.run_loader import (  # noqa: PLC0415
        _config_section,
        resolve_env_config,
        resolve_metabolism_config,
        resolve_ppo_config,
    )

    base = TrainerConfig.load(BASE_CONFIG)
    for seed in SEEDS:
        run = f"{REFERENCE_ARM}/seed{seed}"
        assert resolve_env_config(run) == base.env, f"{run} is not the default arena"
        # Traits are asserted by ABSENCE, and that is the only non-vacuous form the
        # assertion has. ``resolve_traits_config`` returns the defaults for a run that
        # records no traits block, and ``configs/default.yaml`` carries no traits block
        # either, so comparing the two would compare TraitConfig() with itself and pass
        # whatever this run contains. What is worth checking is that the reference arm
        # really is a pre-Milestone-5 run: if it ever records a traits block, it was
        # retrained, and Milestone 5's reference is no longer the arena every earlier
        # figure came from.
        assert _config_section(Path(run), "traits") is None, (
            f"{run} records a traits block, so it is not the pre-Milestone-5 "
            "reference arm this experiment compares against"
        )
        # Milestone 7's block, asserted by absence on the same argument: an absent
        # carcass block IS the damage-weighted split, so comparing
        # ``resolve_carcass_config(run)`` with ``base.carcass`` would compare
        # CarcassConfig() with itself. What is worth checking is that the reference arm
        # predates the block, because a recorded one would mean it was retrained.
        assert _config_section(Path(run), "carcass") is None, (
            f"{run} records a carcass block, so it is not the pre-Milestone-7 "
            "reference arm this experiment compares against"
        )
        assert resolve_ppo_config(run) == base.ppo, f"{run} moved a hyperparameter"
        assert (
            resolve_metabolism_config(run) == base.metabolism
        ), f"{run} is not the default metabolism"
        recorded = TrainerConfig.load(BASE_CONFIG).training
        saved = _reference_training(run)
        for entry in fields(type(recorded)):
            if entry.name in ("experiment", "seed", "iterations"):
                continue
            assert getattr(saved, entry.name) == getattr(recorded, entry.name), (
                f"{run} ran with a different {entry.name}, so it is not comparable "
                "to the swept arms"
            )
        assert (
            saved.iterations == ITERATIONS
        ), f"{run} ran {saved.iterations} iterations, not {ITERATIONS}"
        assert saved.seed == seed, f"{run} records seed {saved.seed}"


def _reference_training(run: str):
    """Return the :class:`TrainingConfig` one run recorded for itself."""
    from src.algorithms.mappo import TrainingConfig, _from_mapping  # noqa: PLC0415
    from src.visualization.run_loader import _config_section  # noqa: PLC0415

    block = _config_section(Path(run), "training")
    assert block is not None, f"{run} carries no training config"
    return _from_mapping(TrainingConfig, block)


def _train(
    config: Path, experiment: str, seed: int, iterations: int, log: Path
) -> float:
    """Train one arm in its own process and return its wall time in seconds.

    A subprocess per run, because ``runs/m3c_sight`` was produced that way and the
    M3d control arm has to reproduce it: twelve trainings sharing one interpreter
    share whatever CUDA and NumPy state the previous one left behind, which is a
    difference the control could not then distinguish from the treatment.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.algorithms.mappo",
                "--config",
                str(config),
                "--experiment",
                experiment,
                "--seed",
                str(seed),
                "--iterations",
                str(iterations),
            ],
            check=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    return time.perf_counter() - started


def train(cost: float, seed: int, iterations: int) -> float:
    """Train one arm of the M3d price sweep."""
    tag = level_tag(cost)
    return _train(
        write_config(cost),
        f"m3d_cost_{tag}",
        seed,
        iterations,
        LOG_DIR / f"m3d_cost_{tag}_seed{seed}.log",
    )


def train_level(
    parameter: Parameter, values: tuple[float, ...], seed: int, iterations: int
) -> float:
    """Train one arm of one map parameter."""
    experiment = parameter.experiment(values)
    config = write_override(
        parameter.fields_moved, values, MAP_CONFIG_DIR / f"{experiment}.yaml"
    )
    return _train(
        config, experiment, seed, iterations, LOG_DIR / f"{experiment}_seed{seed}.log"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the sweep."""
    parser = argparse.ArgumentParser(description="Train a one-field-at-a-time sweep.")
    parser.add_argument(
        "--parameter",
        choices=sorted(PARAMETERS),
        help="Tuning-map dial to sweep. Omit it for the Milestone 3d price sweep.",
    )
    parser.add_argument(
        "--levels",
        type=float,
        nargs="+",
        default=list(LEVELS),
        help="Swing prices in energy. The first is the control and must be 0.0. "
        "Ignored when --parameter is given; those levels live in PARAMETERS.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), help="Training seeds."
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Level tags to train, e.g. --tags naive400. Omit for every level of the "
        "parameter. Milestone 4 needs its trap control trained and checked before the "
        "arms whose arithmetic it tests, and an interrupted sweep costs one arm rather "
        "than four.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=ITERATIONS,
        help="Iterations per run; 80 is Milestone 3c's length. Lower it to smoke test.",
    )
    return parser


def sweep_parameter(
    parameter: Parameter,
    seeds: list[int],
    iterations: int,
    tags: list[str] | None = None,
) -> None:
    """Train every level of one map parameter, skipping the committed default.

    ``tags`` restricts the run to named levels. An unknown tag is an error rather than
    an empty sweep: a typo that trains nothing looks exactly like a sweep that finished,
    and it would be noticed hours later by a report with a missing column.
    """
    check_reference_arm()
    if tags:
        known = {parameter.tag(values) for values in parameter.levels}
        unknown = sorted(set(tags) - known)
        assert not unknown, (
            f"{parameter.key} has no level tagged {unknown}; its levels are "
            f"{sorted(known)}"
        )
    if not parameter.retrain:
        print(
            f"{parameter.key} is already measured and is cited rather than redone; "
            "its arms are at "
            f"{parameter.run_dir(parameter.levels[-1])}. "
            "Report it with scripts/tuning_report.py."
        )
        return
    print(f"=== {parameter.key}: {parameter.summary} ===")
    for values in parameter.levels:
        if tags and parameter.tag(values) not in tags:
            continue
        if parameter.is_default(values) and parameter.reuse_default:
            print(
                f"--- {parameter.tag(values)}: the committed default, reused from "
                f"{REFERENCE_ARM} rather than retrained ---"
            )
            continue
        print(f"--- {parameter.tag(values)} -> {parameter.run_dir(values)} ---")
        for seed in seeds:
            elapsed = train_level(parameter, values, seed, iterations)
            print(f"    seed{seed}  {elapsed:7.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Train every arm of one sweep in turn, control first."""
    arguments = build_arg_parser().parse_args(argv)
    if arguments.parameter:
        sweep_parameter(
            PARAMETERS[arguments.parameter],
            arguments.seeds,
            arguments.iterations,
            arguments.tags,
        )
        return 0
    levels = arguments.levels
    if levels and levels[0] != 0.0:
        print("the control arm (0.0) must run first, so it can be checked first")
        return 1
    for cost in levels:
        share = cost / MEASURED_SWING_VALUE
        print(
            f"=== strike_energy_cost {cost} "
            f"({share:.0%} of the measured {MEASURED_SWING_VALUE} per attempt) ==="
        )
        for seed in arguments.seeds:
            elapsed = train(cost, seed, arguments.iterations)
            print(f"    seed{seed}  {elapsed:7.1f}s  runs/m3d_cost_{level_tag(cost)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
