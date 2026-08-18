"""Diagnostic behind the behavioural claims in the Viewer Phase 1 report, and in
the Milestone 3a balance report.

It produced the numbers those reports quote, so it lives here rather than in an
untracked scratch file: a number nobody else can re-derive is a number taken on
trust, and lint and formatting cover this directory.

Measures, on the same held-out layouts, the three readings of
``captures/episode 1.19 -> 5.09`` that the metric cannot separate:

* pack hunting -- predators converging on one Prey
* food camping -- predators loitering where Prey must come
* an efficient sweep -- a turning circle that happens to sweep the strike arc

Milestone 3a added the balance figures the ecosystem is judged on: deaths split
by cause per team, survivors, episode length, prey-prey separation and herd
cohesion, and the wall band for both teams. Every one of them is read out of the
same episodes the behavioural columns come from, and out of the shipped reward
function rather than a re-derivation of it -- ``herd_proximity_bonuses`` is the
function ``compute_rewards`` calls.

Milestone 3b added the pack-hunting figures, and they are the deliverable rather
than a side table: how many distinct predators damaged each prey that died, how
many were inside strike range at the moment of the kill, how many steps a kill
took, and how many strikes landed against how many killed. The first of those is
read straight out of ``WorldState.damage_dealt`` -- the array the capture reward is
actually split over -- so the measurement and the incentive cannot disagree. Both
proximity bonuses are reported beside their *paid* value, which is now zero for
both: a mechanism that still fires and pays nothing is what this milestone's
control looks like, and dropping the columns would hide it.

Milestone 3c added two columns and they are the ones to read first.
``killers per kill (cyc)`` counts only contributors whose damage landed within one
``STRIKE_COOLDOWN_STEPS`` cycle of the kill: the raw count credits a predator that
wounded the prey 151 decision steps earlier as a co-hunter, which is not converging,
and until 3c it also credited one whose damage the prey had entirely healed off.
``attribution healed`` is the fraction of all credited damage that healing has since
retired -- 0.0 by construction before 3c's decay, when it was instead 18.9% of
attributed damage still being paid for.

Milestone 6 added the **encirclement** columns, and they exist because every other
coordination reading here is a function of damage: ``killers per kill`` counts two
predators damaging one prey inside a strike cycle, so two predators that pen a prey
between them and never land a hit are recorded as no coordination at all. The spread of
predator bearings measured from a shared prey needs no hit to fire. It is reported
against two nulls, because they answer different objections --
``uniform_encirclement_reference`` for "the arena is small so they converge by
accident", and the uniform-random action control for "a policy that does nothing scores
this much".

The ``random`` column is the control every separation figure needs: a policy that
groups no more than chance is not herding. ``uniform_separation_reference`` adds
the geometric null on top of that, because random *actions* barely leave spawn.

Run: ``python -m scripts.viewer_behaviour_probe --run runs/<experiment>/seed0``
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from src.envs.core_env import (
    CONSUME_RANGE,
    DT,
    FRAME_SKIP,
    MOVING_SPEED_EPS,
    STRIKE_ARC_COS,
    STRIKE_RANGE,
    TRIGGER_THRESHOLD,
    ApexMatrixEnv,
)
from src.envs.observation import MAX_SPEED, PREDATOR, PREY, STRIKE_COOLDOWN_STEPS
from src.envs.rewards import (
    HERD_PROXIMITY_COEF,
    HERD_RADIUS,
    HERD_THREAT_RADIUS,
    PACK_PROXIMITY_COEF,
    PACK_RADIUS,
    herd_proximity_bonuses,
    pack_proximity_bonuses,
)
from src.visualization.run_loader import (
    load_team_policies,
    resolve_env_config,
    resolve_carcass_config,
    resolve_identity_config,
    resolve_reproduction_config,
    resolve_metabolism_config,
    resolve_traits_config,
)
from src.visualization.viewer_state import TriggerStats, detect_strikes

# Default run. Repointed by Milestone 3a and again by 3c. Every earlier checkpoint
# is now unloadable rather than merely stale: 3c widened the observation to 120 and 6.1
# widened it again to 136, and
# the centralized state to 7 floats per roster slot, and ``run_loader`` refuses
# pre-3c weights by width. Their figures stand as recorded and are not re-derivable
# here, because the environments they were measured in no longer exist. That is the
# accepted price of having tested an unobservable treatment.
# Repointed by Milestone 3d, and the run it names is the same policy. Adding
# ``strike_energy_cost`` to the metabolism block means every pre-3d run records an
# incomplete one, so ``resolve_metabolism_config`` now refuses ``runs/m3c_sight``
# exactly as it refuses ``runs/m3a_balance`` -- correctly, because a loader that
# decides for itself which missing rate is safe to default is the loader that
# already supplied four unsafe ones. Nothing is lost: at a price of 0.0 the swing
# charge is a no-op, and ``runs/m3d_cost_c000`` reproduces ``runs/m3c_sight`` in
# every training iteration, every evaluation episode and every weight --
# ``scripts/m3d_control_check.py`` is the assertion, not a claim in a comment.
RUN = "runs/m3d_cost_c000/seed0"
EVAL_SEEDS = range(900_000, 900_012)
# "Converging" means inside this radius of the same Prey. Roughly three strike
# ranges: close enough to be committed to that target, not so close that it only
# fires at the instant of contact.
CONVERGE_RADIUS = 3.0 * STRIKE_RANGE
NEAR_PREDATOR = 20.0
# Width of the wall band, in metres. 3m is one agent radius plus clearance, and
# is the band the 42.3% predator wall-stalling figure was measured in.
WALL_BAND = 3.0
# Milestone 6's encirclement instrument. Radius inside which a Predator counts as
# being *at* a Prey, and it is ``PACK_RADIUS`` rather than a number chosen here: that
# is the radius the (zero-priced) pack proximity reward already computes its own
# encirclement term over, so the measurement and the incentive share one geometry and
# cannot disagree about what "converging" means. The strike range would be far too
# tight -- 5 m is contact, and two Predators both in contact is a joint kill, which is
# the metric this one exists to complement rather than repeat.
ENCIRCLE_RADIUS = PACK_RADIUS
# Angular separation, in degrees, above which a Predator pair counts as being on
# opposite sides of its Prey rather than shoulder to shoulder. 90 degrees is the
# threshold this project reports at, and it is also the mean separation of two
# independent uniform bearings, so the
# fraction above it has an isotropic expectation of exactly 0.5 -- see
# :func:`uniform_encirclement_reference`, which measures the arena's own value.
WIDE_SPREAD_DEG = 90.0
# Milestone 8.3. The four behavioural readings taken per predator SLOT rather than
# per team. Speed and strike rate are what an agent does; the two gaps are where it
# does it from -- and a chaser and a blocker differ in exactly those. The order is
# load-bearing: it is the row order of every array in :class:`SlotStats`.
SLOT_STATS = (
    "slot speed m/s",
    "slot strike rate",
    "slot prey gap m",
    "slot ally gap m",
)


class SlotStats:
    """Per predator-slot accumulators, and the reading Milestone 8 is named for.

    Every other column in :class:`Probe` pools the Predator team into one mean, which
    is the one reading that cannot see a division of labour: a chaser and a blocker
    average to two ordinary hunters. These record the same four quantities per slot,
    so the **spread between slots** can be put beside the spread a policy which
    cannot tell its agents apart produces on the identical layouts.

    Three readings come out of it, and none of them is the same question:

    * **Between-slot spread** -- the range of the per-slot means over live
      agent-steps. Counters rather than means, for the reason ``probe_counts`` gives:
      they pool across seeds by addition, and a mean of per-seed means reweights
      seeds whose Predators died at different times.
    * **The spawn floor** -- the same spread from step 0 alone. Spawn positions are
      drawn i.i.d. per roster row from one distribution
      (``ApexMatrixEnv._free_position`` samples uniformly and rejects only obstacle
      overlap, with no dependence on any other agent), so slots do not differ
      *systematically* in where they start; this measures what the realized draw
      contributes anyway over a finite number of episodes. **It is a position control
      for the two gaps and for nothing else**, and the columns are recorded for all
      four rather than blanked so that is visible: speed is identically 0 at step 0
      because the world starts at rest, and the step-0 strike rate is a real
      first action -- every cooldown starts at zero, so the trigger resolves -- rather
      than anything a spawn position did.
    **Two limits of the two spatial columns, measured rather than suspected.** ``slot
    ally gap m`` is **anti-informative** on role agreement: a synthetic perfectly
    specialised policy scores *below* its own control, because the control is a slow
    random walker whose pairwise ordering persists for reasons that have nothing to do
    with a role, and it agrees with itself 0.85-0.92 of the time per draw. ``slot prey
    gap m`` has a usable band about 0.07 wide between chance and its control. Neither
    is a reason to drop the column -- both are printed with their control beside them --
    but a rise on either carries less than the same rise on the strike rate.

    * **Role stability inside one episode** -- whether a slot keeps its behavioural
      signature or the spread is noise resampled each step. For each pair of slots,
      over the steps where **both** are alive, the sign of the difference in the
      first half of that overlap is compared with the sign in the second half.
      Chance is 0.5 for an exchangeable process and **the arm's own uniform-random
      control is the reference rather than 0.5**, because a slowly drifting agent
      persists in space for reasons that have nothing to do with a role: measured, the
      random control agrees with itself on the two gaps 0.80-0.87 of the time.

    The episode is buffered rather than streamed, because a pair's overlap window --
    and therefore its midpoint -- is not known until the episode has ended. It costs
    at most ``len(SLOT_STATS) x slots x max_cycles`` floats and is cleared at every
    episode boundary.
    """

    def __init__(self, slots: int) -> None:
        """Allocate one accumulator row per statistic and one column per slot."""
        self.slots = slots
        shape = (len(SLOT_STATS), slots)
        self.total = np.zeros(shape, dtype=np.float64)
        self.count = np.zeros(shape, dtype=np.float64)
        self.spawn_total = np.zeros(shape, dtype=np.float64)
        self.spawn_count = np.zeros(shape, dtype=np.float64)
        # The three moments of the per-(episode, slot) cell means. Between-slot and
        # total sums of squares both follow from these, so the arithmetic of "how much
        # of the variation is the slot rather than the episode" survives pooling by
        # addition. What does NOT survive it is the question: pooling three
        # independently trained seeds asks whether slot 2 is the blocker in all of them,
        # and the answer is a strong no even for perfectly specialised policies. Read
        # per seed -- ``slot_readings`` says how far the pooled figure falls.
        self.cell_total = np.zeros(shape, dtype=np.float64)
        self.cell_square = np.zeros(shape, dtype=np.float64)
        self.cell_count = np.zeros(shape, dtype=np.float64)
        self.agree = np.zeros(len(SLOT_STATS), dtype=np.float64)
        self.compared = np.zeros(len(SLOT_STATS), dtype=np.float64)
        self._episode: list[dict[int, tuple[np.ndarray, np.ndarray]]] = [
            {} for _ in range(slots)
        ]

    def record(
        self, slot: int, step: int, values: np.ndarray, valid: np.ndarray
    ) -> None:
        """Add one live Predator-step of readings for one slot.

        ``valid`` is per statistic rather than per step: a Predator alone in an arena
        whose other Predators have all starved has a speed and no ally gap, and
        folding a sentinel distance into that mean would be an invented number. An
        invalid statistic advances neither its sum nor its denominator.
        """
        values = np.asarray(values, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        self.total[:, slot] += np.where(valid, values, 0.0)
        self.count[:, slot] += valid
        self._episode[slot][int(step)] = (values, valid)

    def _window(self, slot: int, steps: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(sums, counts)`` for one slot over an explicit list of steps."""
        total = np.zeros(len(SLOT_STATS), dtype=np.float64)
        count = np.zeros(len(SLOT_STATS), dtype=np.float64)
        for step in steps:
            values, valid = self._episode[slot][step]
            total += np.where(valid, values, 0.0)
            count += valid
        return total, count

    def close_episode(self) -> None:
        """Fold the buffered episode into the cell moments and the pair agreement."""
        for slot in range(self.slots):
            steps = sorted(self._episode[slot])
            if not steps:
                continue
            total, count = self._window(slot, steps)
            live = count > 0.0
            means = total / np.maximum(count, 1.0)
            self.cell_count[:, slot] += live
            self.cell_total[:, slot] += np.where(live, means, 0.0)
            self.cell_square[:, slot] += np.where(live, means * means, 0.0)
            if steps[0] == 0:
                values, valid = self._episode[slot][0]
                self.spawn_total[:, slot] += np.where(valid, values, 0.0)
                self.spawn_count[:, slot] += valid
        self._pair_agreement()
        self._episode = [{} for _ in range(self.slots)]

    def _pair_agreement(self) -> None:
        """Compare each pair of slots across the halves of its own overlap window.

        The window is the steps on which **both** slots are alive, split at its own
        midpoint rather than at the episode's: ~3.3 of 4 Predators starve per episode
        at the shipped default, so a fixed midpoint would discard most pairs for the
        very reason the pair is interesting. A tie in either half is neither agreement
        nor disagreement and enters neither the numerator nor the denominator, which
        keeps two slots that both did nothing out of the reading.

        Two cases are dropped rather than counted, and the ``empty`` test below does
        both. A pair whose overlap is a single step splits into an empty first half and
        a one-step second, so it contributes nothing -- if it were counted it would
        compare a half with itself and agree by construction, and at this starvation
        rate those pairs are common enough to carry the column on their own. A statistic
        with no valid sample in one half is dropped for that statistic alone, which is
        why the check sits inside the per-statistic loop.
        """
        for left in range(self.slots):
            for right in range(left + 1, self.slots):
                shared = sorted(set(self._episode[left]) & set(self._episode[right]))
                middle = len(shared) // 2
                halves = (shared[:middle], shared[middle:])
                readings = [
                    (self._window(left, window), self._window(right, window))
                    for window in halves
                ]
                for index in range(len(SLOT_STATS)):
                    empty = any(
                        side[1][index] <= 0.0 for half in readings for side in half
                    )
                    if empty:
                        continue
                    signs = [
                        np.sign(
                            half[0][0][index] / half[0][1][index]
                            - half[1][0][index] / half[1][1][index]
                        )
                        for half in readings
                    ]
                    if signs[0] == 0.0 or signs[1] == 0.0:
                        continue
                    self.compared[index] += 1.0
                    self.agree[index] += float(signs[0] == signs[1])

    @classmethod
    def merged(cls, parts: list[SlotStats]) -> SlotStats:
        """Return the element-wise sum of several accumulators, for pooling seeds."""
        pooled = cls(parts[0].slots)
        for part in parts:
            assert part.slots == pooled.slots, (
                "cannot pool slot statistics over rosters of different sizes: "
                f"{part.slots} against {pooled.slots}"
            )
            for name in (
                "total",
                "count",
                "spawn_total",
                "spawn_count",
                "cell_total",
                "cell_square",
                "cell_count",
                "agree",
                "compared",
            ):
                getattr(pooled, name)[...] += getattr(part, name)
        return pooled


def slot_readings(slots: SlotStats) -> dict[str, dict[str, float]]:
    """Reduce per-slot accumulators to the quantities Milestone 8.3 reports.

    One entry per statistic in :data:`SLOT_STATS`, each carrying the four per-slot
    means, the spread between them, the spawn-only spread that is the position
    control, the share of cell variance the slot explains, and the role-stability
    agreement. ``nan`` wherever a denominator is empty, never zero: a slot that never
    lived has no mean, and zero would read as "it did nothing".

    ``slot share of variance`` is the between-slot sum of squares over the total, taken
    across the per-(episode, slot) cells. **Read it per seed. Pooled over seeds it is
    attenuated toward the null by role permutation and it is NOT a lower bound** -- the
    claim that it was is withdrawn, and it was wrong in the direction that mattered.
    Three seeds are three independently trained policies and nothing makes slot 2 the
    blocker in all of them, so pooling puts a *between*-slot difference into the
    within-slot term whenever the seeds assign the roles differently. Measured on a
    hand-written, perfectly specialised chaser/blocker run three times with the
    slot-to-role map permuted: 0.9997 0.9996 0.9997 per seed, **0.1096 pooled**. The
    pooled figure is a floor on nothing; the per-seed ones are the reading.

    The null also falls with the number of cells, so a figure taken over one seed's 48
    cells has no reference in one taken over a five-draw control's 240: measured over
    3,000 noise draws through this code, 0.0638 against 0.0128. See
    ``scripts/m4_time_report.control_probes_by_draw``.

    ``spread`` is in the statistic's own units, so it is not comparable between a
    trained arm and a random one on a column whose *level* differs -- a trained
    Predator team runs at 3.6 m/s against the control's 1.7, and a proportional spread
    would scale with that. The report divides by the mean for exactly this reason; the
    raw spread is kept here because the ratio is undefined when the mean is zero.
    """
    reading: dict[str, dict[str, float]] = {}
    for index, name in enumerate(SLOT_STATS):
        count = slots.count[index]
        live = count > 0.0
        means = np.where(live, slots.total[index] / np.maximum(count, 1.0), np.nan)
        spawn_count = slots.spawn_count[index]
        spawn_live = spawn_count > 0.0
        spawn = np.where(
            spawn_live,
            slots.spawn_total[index] / np.maximum(spawn_count, 1.0),
            np.nan,
        )
        cells = slots.cell_count[index]
        occupied = cells > 0.0
        total_cells = float(cells.sum())
        sums = slots.cell_total[index]
        correction = float(sums.sum()) ** 2 / max(total_cells, 1.0)
        squares = sums[occupied] ** 2 / cells[occupied]
        between = float(np.sum(squares)) - correction
        total_ss = float(slots.cell_square[index].sum()) - correction
        empty = float("nan")
        spread = float(np.ptp(means[live])) if live.any() else empty
        reading[name] = {
            "per slot": [float(value) for value in means],
            "agent-steps": [float(value) for value in count],
            "spread": spread,
            "spawn per slot": [float(value) for value in spawn],
            "spawn spread": (
                float(np.ptp(spawn[spawn_live])) if spawn_live.any() else float("nan")
            ),
            "slot share of variance": (
                between / total_ss
                if total_cells > 1.0 and total_ss > 0.0
                else float("nan")
            ),
            "cells": total_cells,
            "role agreement": (
                float(slots.agree[index] / slots.compared[index])
                if slots.compared[index]
                else float("nan")
            ),
            "role pairs": float(slots.compared[index]),
        }
    return reading


class Probe:
    """Accumulate per-step behavioural statistics over a set of episodes."""

    def __init__(self, num_predators: int, full_roster: int) -> None:
        self.full_roster = full_roster
        self.predator_speed: list[float] = []
        self.prey_speed: list[float] = []
        self.abs_steer: list[float] = []
        self.sprint: list[float] = []
        self.pairwise_separation: list[float] = []
        self.prey_separation: list[float] = []
        self.predator_food_gap: list[float] = []
        self.prey_food_gap: list[float] = []
        # R4. ``distinct targets`` used to be sampled only while the prey roster
        # was still full, i.e. before any prey died -- which excluded almost all of
        # the period it exists to measure, since convergence on a *wounded* prey can
        # only happen after damage lands. Four columns now, and the sample count and
        # mean episode step of each are reported beside them, because that gate is
        # what made the old figure unreadable rather than merely noisy.
        self.distinct_targets: list[float] = []
        self.distinct_per_predator: list[float] = []
        self.distinct_after_wound: list[float] = []
        self.distinct_steps: list[int] = []
        self.distinct_wound_steps: list[int] = []
        self.distinct_rostered: list[float] = []
        self.distinct_rostered_steps: list[int] = []
        # Set by ``run_episode`` once any prey has taken damage this episode, and
        # cleared at reset. Read off the strike bookkeeping rather than off
        # ``damage_dealt.any()``, which decays back to zero when a wound fully heals.
        self.wound_seen = False
        self.converging_on_victim: list[int] = []
        # Milestone 6. Encirclement, which is the reading the joint-kill share cannot
        # give: two Predators can herd a Prey between them for a hundred steps and land
        # nothing, and every coordination column this project has is a function of
        # damage, so that episode is invisible. One sample per (Prey, Predator pair,
        # step) with both Predators inside ``ENCIRCLE_RADIUS`` of that Prey: the
        # angular separation of the two bearings measured **from the Prey**, in degrees,
        # 180 for opposite sides and 0 for shoulder to shoulder.
        self.encircle_spread: list[float] = []
        # Per live Prey per step, on the steps where two Predators are alive at all:
        # whether two or more of them are inside the radius, i.e. whether the pair
        # samples above had an opportunity to exist. Reported beside the spread for the
        # same reason ``trigger ready frac`` is reported beside the discipline ratio --
        # a mean over pairs says nothing about how often a pair occurs.
        self.encircle_opportunity: list[float] = []
        # How many Predators are inside the radius when two or more are, so a rise in
        # the spread cannot be read without knowing whether it came from more animals.
        self.encircle_pack: list[float] = []
        # Per live Prey per step: whether two Predators were alive to encircle it. The
        # conditioning fraction of the column above, and it is not decoration here --
        # ~3.3 of 4 Predators starve per episode at the default, so a denominator of all
        # live Prey-steps would measure Predator mortality and call it coordination.
        self.encircle_possible: list[float] = []
        self.capture_food_gap: list[float] = []
        self.prey_threat_gap: list[float] = []
        self.flee_alignment: list[float] = []
        # The decisive spray-versus-aim measurement: is the trigger
        # conditioned on a Prey actually being inside the strike wedge?
        self.trigger_with_target: list[float] = []
        self.trigger_without_target: list[float] = []
        self.wedge_opportunity: list[float] = []
        # R3. The same two probabilities restricted to steps on which the trigger
        # actually resolves. ``_resolve_strikes`` drops any pull made on cooldown, so
        # on the ~85% of predator steps that are on cooldown the trigger channel is a
        # behavioural no-op and conditioning on the wedge cannot pay anything. Mixing
        # those steps in dilutes the ratio toward 1.0 -- the identical error that made
        # ``killers per kill`` read 1.212 raw against 1.067 within a strike cycle.
        self.ready_with_target: list[float] = []
        self.ready_without_target: list[float] = []
        self.ready_fraction: list[float] = []
        self.ready_wedge_opportunity: list[float] = []
        # Milestone 3d. The same two probabilities again, restricted further to
        # steps on which the Predator could **certainly** afford the swing.
        # Pricing a swing reintroduces exactly the dilution the cooldown
        # restriction removed: on a step where the pull cannot be paid for, the
        # trigger channel is a behavioural no-op again and conditioning it on
        # the wedge cannot pay anything, so mixing those steps in pulls the
        # ratio toward 1.0 -- and pulls it harder as the price rises, which
        # would bias the sweep against its own treatment.
        #
        # ``certainly`` because the probe reads energy before the step and the
        # arena gates on what is left after the physiology drain. Steps inside
        # that band are ambiguous and are counted rather than guessed at; the
        # band is ``_max_step_drain`` wide, i.e. 1.35 of 100 energy.
        self.afford_with_target: list[float] = []
        self.afford_without_target: list[float] = []
        self.ambiguous_ready = 0
        # Frames showed predators piling into corners once nothing was in
        # reach; the arena clamp zeroes velocity at a wall, so a policy that
        # always thrusts forward stalls there.
        self.forward_thrust: list[float] = []
        self.near_wall: list[float] = []
        self.prey_near_wall: list[float] = []
        self.stalled: list[float] = []
        # Milestone 5. Per living Prey per step: whether it is holding still at or
        # below ``MOVING_SPEED_EPS`` -- the freeze-to-hide predicate itself -- and
        # whether that freeze is actually concealing it, i.e. whether the nearest
        # Predator is beyond ``flush_distance``. Recorded whether or not hiding is
        # switched on, which is the point: on an arm with the trait off these are the
        # counterfactual, so "how often would hiding have fired" has a control.
        #
        # Sampled on pre-step velocity, and here that is exact rather than
        # approximate: ``observe`` runs before ``env.step``, so it reads the same
        # velocities the observation the policy just acted on was built from, which
        # is the state the hiding rule was evaluated at.
        self.prey_frozen: list[float] = []
        self.prey_concealed: list[float] = []
        # The same occupancy at the threshold the arena itself branches on, and the
        # two are not interchangeable. ``_update_physiology`` charges the resting
        # rate only below ``MOVING_SPEED_EPS`` = 0.1 m/s, five times stricter than
        # the 0.5 above, so a predator drifting at 0.3 m/s reads as stalled in that
        # column and is charged the full *moving* rate in the arena. ``stalled``
        # says how slow a policy got; this says whether resting was ever priced as
        # resting, which is the only version of the question the metabolic idling
        # loophole is asked at.
        self.rest_branch: list[float] = []
        # Milestone 3a. The herd term read out of the shipped reward function,
        # per living prey per step: what it pays, and how often it pays anything
        # at all. A reward that fires but changes nothing is the failure mode.
        self.herd_bonus: list[float] = []
        self.herd_firing: list[float] = []
        self.herded: list[float] = []
        self.nearest_ally: list[float] = []
        self.predator_energy: list[float] = []
        self.prey_energy: list[float] = []
        # Milestone 3b. Both proximity terms are priced at 0.0, so both bonus
        # columns are read out of the shipped functions and reported beside their
        # paid value: a mechanism that still fires and pays nothing is what a
        # control looks like, and dropping the column would hide it.
        self.pack_bonus: list[float] = []
        # The pack-hunting measurements. ``killers_per_victim`` is the direct one --
        # how many distinct predators actually damaged each prey that died -- and it
        # is read out of the world's own attribution matrix, which is the array the
        # reward split is computed from rather than a reconstruction of it.
        self.killers_per_victim: list[int] = []
        # Milestone 3c. Contributors whose damage landed within one strike cycle of
        # the killing blow, beside the raw count. The raw figure counts a predator
        # that wounded the prey 151 decision steps earlier as a co-hunter, which is
        # not pack hunting -- and until 3c it also counted one whose damage the prey
        # had fully healed off. This is the honest one for "did they converge".
        self.killers_within_cycle: list[int] = []
        # Milestone 7. The contributors that were actually PAID, which is the LIVING
        # subset of ``killers_per_victim``: ``_apply_damage`` zeroes dead rows and
        # renormalizes the damage share over whoever is left, so a Predator that
        # wounded this Prey and has since starved sits in the raw count and in no
        # payout. The difference is small and it is not zero -- the reference arm holds
        # 90 raw contributor-victim pairs and 89 living -- and it is the whole gap
        # between "the counterfactual is exactly ``killers/kill (raw)``" and what the
        # split rule would really have paid on the same kills.
        self.paid_per_victim: list[int] = []
        # And the discontinuity that undivided credit has at zero, recorded rather than
        # removed: ``contributed = damage_share > 0.0`` sets no floor, so one hit is
        # paid the same whole capture as half the work. These are the paid contributors
        # OTHER than the largest one on each shared kill -- the share each held, and
        # whether its last hit landed outside the finishing strike cycle, which is the
        # difference between converging on a kill and having grazed the victim once
        # fifteen seconds earlier.
        self.minor_paid_share: list[float] = []
        self.minor_paid_stale: list[int] = []
        self.shared_paid_victims = 0
        self.shared_paid_stale = 0
        # Capture credit as the arena itself paid it, summed over the whole rollout:
        # one per dead Prey under the split rule and one per paid contributor under
        # undivided credit. Read out of ``capture_credit`` rather than reconstructed,
        # so the payout table is a measurement of the rule and not of this probe.
        self.credit_paid = 0.0
        # Landed strikes it actually took to kill each prey that died. The aggregate
        # ``strikes landed/ep / kills/ep`` ratio cannot answer this -- it divides by
        # kills a strike count that also includes wounds on prey which never died --
        # and "a lone kill is 2 strikes" is a claim about this quantity.
        self.strikes_per_victim: list[int] = []
        self.in_strike_range_of_kill: list[int] = []
        self.kill_duration: list[int] = []
        self.strikes_landed = 0
        # Attributed damage ever credited, and how much of it healing has retired.
        # Zero by construction before Milestone 3c's decay; the ratio is what B4's
        # capture split is now computed over.
        self.attributed = 0.0
        self.decayed = 0.0
        # Energy held at truncation by each surviving agent, per team. The
        # denominator is the survivor count, which is what SURVIVAL_ENERGY_COEF
        # prices; a roster denominator would report a full-bellied lone survivor as
        # starving.
        self.survivor_energy: dict[str, list[float]] = {PREDATOR: [], PREY: []}
        self.triggers = TriggerStats.empty(num_predators)
        # Milestone 8.3, and the only accumulator here that is not pooled over the
        # Predator team. See :class:`SlotStats`: four predators sharing one network is
        # the last structural candidate for the missing coordination, and a team mean
        # is the reading that cannot see whether they hold different roles.
        self.slots = SlotStats(num_predators)
        # World rows that pulled the trigger this step with a cooldown that lets it
        # resolve. ``run_episode`` asserts this against the arena's own strike
        # detection, which is what pins the ``cooldown <= 1`` predicate rather than
        # leaving an off-by-one in the denominator of the R3 columns.
        self.pending_pulls: list[int] = []
        # Pre-step energy of each of those rows, and the count of pulls the
        # arena refused for want of it. Milestone 3d prices a swing, so an
        # off-cooldown pull can now fail to resolve because the Predator cannot
        # afford it -- and that is a different thing from choosing not to fire.
        # A fall in attempts means nothing until the two are separated.
        self.pending_energy: dict[int, float] = {}
        self.refused_pulls = 0
        self.captures = 0
        self.grazes = 0
        self.episodes = 0
        # Deaths by cause, per team, plus survivors and length per episode.
        self.starvations = {PREDATOR: 0, PREY: 0}
        self.predations = 0
        self.survivors = {PREDATOR: [], PREY: []}
        self.lengths: list[int] = []

    def summary(self) -> dict[str, float]:
        """Reduce every accumulator to a mean, with counts where they matter."""

        def mean(values: list) -> float:
            return float(np.mean(values)) if len(values) else float("nan")

        episodes = max(self.episodes, 1)
        return {
            "episode length": mean(self.lengths),
            "kills/ep": self.captures / episodes,
            "strikes landed/ep": self.strikes_landed / episodes,
            # Landed strikes that did not kill. Before damage this was identically
            # zero because one hit was one kill.
            "wounds/ep": (self.strikes_landed - self.captures) / episodes,
            "kill duration steps": mean(self.kill_duration),
            "killers per kill": mean([float(v) for v in self.killers_per_victim]),
            "killers per kill (cyc)": mean(
                [float(v) for v in self.killers_within_cycle]
            ),
            "strikes per kill": mean([float(v) for v in self.strikes_per_victim]),
            "attribution healed": (
                self.decayed / self.attributed if self.attributed else float("nan")
            ),
            "preds in strike range": mean(
                [float(v) for v in self.in_strike_range_of_kill]
            ),
            "grazes/ep": self.grazes / episodes,
            "pred starved/ep": self.starvations[PREDATOR] / episodes,
            "prey starved/ep": self.starvations[PREY] / episodes,
            "prey eaten/ep": self.predations / episodes,
            "pred survivors": mean(self.survivors[PREDATOR]),
            "prey survivors": mean(self.survivors[PREY]),
            "pred energy": mean(self.predator_energy),
            "prey energy": mean(self.prey_energy),
            "pred survivor E": mean(self.survivor_energy[PREDATOR]),
            "prey survivor E": mean(self.survivor_energy[PREY]),
            "pred speed m/s": mean(self.predator_speed),
            "prey speed m/s": mean(self.prey_speed),
            "|steer| cmd": mean(self.abs_steer),
            "sprint frac": mean(self.sprint),
            "pred-pred sep m": mean(self.pairwise_separation),
            "prey-prey sep m": mean(self.prey_separation),
            "pack bonus/step": mean(self.pack_bonus),
            "pack paid/step": PACK_PROXIMITY_COEF * mean(self.pack_bonus),
            "herd bonus/step": mean(self.herd_bonus),
            "herd paid/step": HERD_PROXIMITY_COEF * mean(self.herd_bonus),
            "herd fires frac": mean(self.herd_firing),
            "prey with ally frac": mean(self.herded),
            "nearest ally m": mean(self.nearest_ally),
            "pred-food gap m": mean(self.predator_food_gap),
            "prey-food gap m": mean(self.prey_food_gap),
            # R4. Ungated is the headline; the roster-gated figure Milestone 3c
            # reported is kept beside it with both sample counts and mean episode
            # steps, because the gap between those is the whole defect.
            "distinct tgt/pred": mean(self.distinct_per_predator),
            "distinct targets": mean(self.distinct_targets),
            "distinct tgt samples": float(len(self.distinct_targets)),
            "distinct tgt mean step": mean(self.distinct_steps),
            "distinct tgt/pred wounded": mean(self.distinct_after_wound),
            "wounded samples": float(len(self.distinct_after_wound)),
            "wounded mean step": mean(self.distinct_wound_steps),
            "distinct tgt (rostered)": mean(self.distinct_rostered),
            "rostered samples": float(len(self.distinct_rostered)),
            "rostered mean step": mean(self.distinct_rostered_steps),
            "preds near victim": mean([float(v) for v in self.converging_on_victim]),
            # Milestone 6's encirclement columns. The first is the mean over Predator
            # *pairs*, the second the share of those pairs on opposite sides, and the
            # last two are the denominators without which neither is readable.
            "encircle spread deg": mean(self.encircle_spread),
            "share of pairs >90 deg": mean(
                [float(value > WIDE_SPREAD_DEG) for value in self.encircle_spread]
            ),
            "encircled prey frac": mean(self.encircle_opportunity),
            "preds per encircled prey": mean(self.encircle_pack),
            "2+ preds alive frac": mean(self.encircle_possible),
            "capture-food gap m": mean(self.capture_food_gap),
            "prey-threat gap m": mean(self.prey_threat_gap),
            "flee alignment": mean(self.flee_alignment),
            "thrust>0 frac": mean(self.forward_thrust),
            "pred within 3m wall": mean(self.near_wall),
            "prey within 3m wall": mean(self.prey_near_wall),
            "stalled (<0.5 m/s)": mean(self.stalled),
            f"rest branch (<={MOVING_SPEED_EPS} m/s)": mean(self.rest_branch),
            "prey frozen frac": mean(self.prey_frozen),
            "prey concealed frac": mean(self.prey_concealed),
            "P(prey in wedge)": mean(self.wedge_opportunity),
            "P(fire | in wedge)": mean(self.trigger_with_target),
            "P(fire | no target)": mean(self.trigger_without_target),
            # R3. The same three restricted to steps on which the trigger resolves.
            # ``trigger ready frac`` is the dilution factor: it is the share of
            # predator steps on which the three columns above measure anything.
            "trigger ready frac": mean(self.ready_fraction),
            "P(wedge | ready)": mean(self.ready_wedge_opportunity),
            "P(fire | wedge, ready)": mean(self.ready_with_target),
            "P(fire | none, ready)": mean(self.ready_without_target),
            # Milestone 3d: the same pair over the steps where the swing was
            # certainly affordable as well as off cooldown.
            "P(fire | wedge, afford)": mean(self.afford_with_target),
            "P(fire | none, afford)": mean(self.afford_without_target),
            "ready steps of unknown affordability": float(self.ambiguous_ready),
            "trigger duty": float(np.mean(self.triggers.duty_cycle)),
            "attempts/ep": float(self.triggers.attempts.sum()) / episodes,
            # Milestone 3d. Off-cooldown pulls the swing price refused, which
            # are not attempts and must not be read as trigger discipline.
            "refused pulls/ep": self.refused_pulls / episodes,
            "hit rate": float(self.triggers.hits.sum())
            / max(float(self.triggers.attempts.sum()), 1.0),
        }


def _max_step_drain(metabolism) -> float:
    """Return the most energy one decision step can burn, sprinting at full effort.

    The slack in the affordability assertions in :func:`run_episode`. The probe
    reads energy *before* the step and the arena gates the swing on the energy left
    *after* the physiology drain, so the two differ by at most this.
    """
    return (
        (metabolism.base_drain + metabolism.move_drain + metabolism.sprint_drain)
        * FRAME_SKIP
        * DT
    )


def _wall_fraction(positions: np.ndarray, arena_size: float) -> list[float]:
    """Return, per row, whether the agent is inside the wall band."""
    if not positions.shape[0]:
        return []
    edge = np.minimum(positions, arena_size - positions).min(axis=1)
    return (edge < WALL_BAND).astype(float).tolist()


def _upper_pairwise(positions: np.ndarray) -> list[float]:
    """Return every unordered pairwise distance among ``positions``."""
    if positions.shape[0] < 2:
        return []
    offsets = positions[None, :, :] - positions[:, None, :]
    gaps = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
    return gaps[np.triu_indices(positions.shape[0], k=1)].tolist()


def _observe_encirclement(probe: Probe, offsets: np.ndarray, gaps: np.ndarray) -> None:
    """Record the angular spread of every Predator pair sharing one Prey.

    Milestone 6's measure, and the reason it exists is that every coordination column
    this project has is a function of **damage**: two Predators that pen a Prey between
    them and never land a hit are indistinguishable, on those columns, from two
    Predators ignoring each other. "They are trying to coordinate and it is not good"
    is therefore not currently falsifiable, and this is the reading that makes it so.

    Args:
        probe: Accumulator to extend.
        offsets: ``prey - predator`` per pair, shape ``(predators, prey, 2)``, exactly
            as the caller already built it for the target columns. Bearings are measured
            from the **Prey**, so the sign is flipped here rather than a second
            difference being taken.
        gaps: Matching distances, shape ``(predators, prey)``.

    Two implementation notes:

    * The samples are **pairs**, not Prey. Three Predators inside the radius contribute
      three pair-observations, which is what makes "the fraction above 90 degrees" a
      fraction of something, and it is the unit the metric is defined in.
    * The pair matrix is ``(prey, predators, predators)`` -- at most 8 x 4 x 4 -- so it
      is built whole and read through the upper triangle rather than looped over. A
      Python loop over pairs would be four times the NumPy calls for a 16-element array.
    """
    inside = (gaps <= ENCIRCLE_RADIUS).T  # (prey, predators)
    counted = inside.sum(axis=1)
    encircled = counted >= 2
    probe.encircle_opportunity.extend(encircled.astype(float).tolist())
    if not encircled.any():
        return
    probe.encircle_pack.extend(counted[encircled].astype(float).tolist())
    # Bearing of each Predator as seen FROM the Prey, hence the negated offset.
    bearings = np.arctan2(-offsets[:, :, 1], -offsets[:, :, 0]).T  # (prey, predators)
    separation = np.abs(
        (bearings[:, :, None] - bearings[:, None, :] + np.pi) % (2.0 * np.pi) - np.pi
    )
    pair = inside[:, :, None] & inside[:, None, :]
    rows, columns = np.triu_indices(inside.shape[1], k=1)
    valid = pair[:, rows, columns]
    probe.encircle_spread.extend(
        np.degrees(separation[:, rows, columns][valid]).tolist()
    )


def observe(env: ApexMatrixEnv, probe: Probe, actions: dict) -> None:
    """Record the pre-step geometry and the commanded action channels."""
    world = env.world
    predators = world.team_rows(PREDATOR)
    prey = world.team_rows(PREY)
    positions = world.positions
    cost = env.metabolism.strike_energy_cost
    slack = _max_step_drain(env.metabolism)

    probe.pending_pulls = []
    probe.pending_energy = {}
    for agent_id, action in actions.items():
        row = world.agent_index[agent_id]
        if not world.is_predator[row]:
            continue
        probe.abs_steer.append(abs(float(action[1])))
        probe.sprint.append(float(action[2]) > 0.5)
        probe.forward_thrust.append(float(action[0]) > 0.0)
        speed = float(np.linalg.norm(world.velocities[row]))
        probe.stalled.append(float(speed < 0.5))
        # The complement of the arena's own predicate -- ``_update_physiology``
        # branches on ``speed > MOVING_SPEED_EPS`` -- rather than a second threshold
        # picked here. Read as an **upper bound** on rest-branch occupancy: this is
        # pre-step velocity, like every other column, while the arena charges its
        # branch on *commanded* speed three times per decision step, so a predator
        # the wall clamp has stopped counts as at rest here and pays the moving rate
        # there.
        probe.rest_branch.append(float(speed <= MOVING_SPEED_EPS))
        firing = float(action[3]) > TRIGGER_THRESHOLD
        # Whether this pull will actually resolve. ``_advance_timers`` decrements
        # every cooldown *before* ``_resolve_triggers``, so a predator carrying 1
        # here reaches the gate at 0 and swings; the predicate is ``<= 1`` on
        # pre-step state, not ``<= 0``. Asserted against the arena's own strike
        # count in ``run_episode`` rather than trusted.
        ready = bool(world.cooldown[row] <= 1)
        probe.ready_fraction.append(float(ready))
        in_wedge = False
        prey_gap = 0.0
        if prey.size:
            offsets = positions[prey] - positions[row]
            gaps = np.linalg.norm(offsets, axis=1)
            prey_gap = float(gaps.min())
            heading = np.array(
                [np.cos(world.orientations[row]), np.sin(world.orientations[row])]
            )
            bearings = offsets @ heading / np.maximum(gaps, 1e-6)
            in_wedge = bool(
                np.any((gaps <= STRIKE_RANGE) & (bearings >= STRIKE_ARC_COS))
            )
        probe.wedge_opportunity.append(float(in_wedge))
        if in_wedge:
            probe.trigger_with_target.append(float(firing))
        else:
            probe.trigger_without_target.append(float(firing))
        if ready:
            probe.ready_wedge_opportunity.append(float(in_wedge))
            if in_wedge:
                probe.ready_with_target.append(float(firing))
            else:
                probe.ready_without_target.append(float(firing))
            energy = float(world.energy[row])
            # ``max(0, ...)`` and not ``energy >= cost + slack``, and the difference
            # is the whole control arm: energy is floored at zero, so at a price of
            # 0.0 every row can certainly afford the swing including one on an empty
            # stomach, and the tighter form would have excluded 1,121 starving
            # Predator steps from the control's denominator and none from the priced
            # levels' -- a comparison across levels that moves for the wrong reason.
            if max(0.0, energy - slack) >= cost:
                if in_wedge:
                    probe.afford_with_target.append(float(firing))
                else:
                    probe.afford_without_target.append(float(firing))
            elif energy >= cost:
                probe.ambiguous_ready += 1
        if firing and ready:
            probe.pending_pulls.append(row)
            probe.pending_energy[row] = float(world.energy[row])
        # Milestone 8.3, the same step read per SLOT instead of per team.
        # ``world.team_slot`` is this row's index within its own team's roster and is
        # fixed for the episode, so a starved teammate renumbers nobody. The strike
        # channel is the pull that will actually resolve -- ``firing and ready`` -- and
        # not the raw trigger, for the reason the R3 columns exist: on the ~85% of
        # Predator steps that are on cooldown the trigger is a behavioural no-op, so a
        # raw rate would report cooldown occupancy as a difference between slots.
        allies = predators[predators != row]
        probe.slots.record(
            slot=int(world.team_slot[row]),
            step=int(world.step),
            values=np.array(
                [
                    speed,
                    float(firing and ready),
                    prey_gap,
                    (
                        float(
                            np.min(
                                np.linalg.norm(
                                    positions[allies] - positions[row], axis=1
                                )
                            )
                        )
                        if allies.size
                        else 0.0
                    ),
                ]
            ),
            # The two gaps are undefined rather than zero when there is nothing to
            # measure them to: a lone survivor has no ally gap, and an arena whose
            # Prey are all dead has no prey gap. Zero would read as "in contact".
            valid=np.array([True, True, bool(prey.size), bool(allies.size)]),
        )

    probe.near_wall.extend(_wall_fraction(positions[predators], env.arena_size))
    probe.prey_near_wall.extend(_wall_fraction(positions[prey], env.arena_size))
    probe.pairwise_separation.extend(_upper_pairwise(positions[predators]))
    probe.prey_separation.extend(_upper_pairwise(positions[prey]))
    if predators.size:
        speeds = np.linalg.norm(world.velocities[predators], axis=1)
        probe.predator_speed.extend(speeds.tolist())
        probe.predator_energy.extend(world.energy[predators].tolist())
        # The encirclement term as compute_rewards computes it, not a
        # reconstruction. PACK_PROXIMITY_COEF is 0.0, so this is what the control
        # would have been paid.
        probe.pack_bonus.extend(pack_proximity_bonuses(world)[predators].tolist())
    if prey.size:
        prey_speeds = np.linalg.norm(world.velocities[prey], axis=1)
        probe.prey_speed.extend(prey_speeds.tolist())
        probe.prey_energy.extend(world.energy[prey].tolist())
        frozen = prey_speeds <= MOVING_SPEED_EPS
        probe.prey_frozen.extend(frozen.astype(float).tolist())
        # An extinct Predator team conceals every frozen Prey trivially: there is
        # nobody the flush distance could be measured from, and inf is the honest
        # reading rather than zero.
        threat = (
            np.linalg.norm(
                positions[prey][:, None, :] - positions[predators][None, :, :], axis=2
            ).min(axis=1)
            if predators.size
            else np.full(prey.size, np.inf)
        )
        probe.prey_concealed.extend(
            (frozen & (threat > env.traits.flush_distance)).astype(float).tolist()
        )
    if world.food_positions.size:
        for rows, sink in (
            (predators, probe.predator_food_gap),
            (prey, probe.prey_food_gap),
        ):
            if not rows.size:
                continue
            active = world.food_positions[world.food_active]
            if not active.size:
                continue
            offsets = active[None, :, :] - positions[rows][:, None, :]
            gaps = np.sqrt(np.einsum("pfd,pfd->pf", offsets, offsets))
            sink.extend(gaps.min(axis=1).tolist())
    if prey.size:
        # The herd term exactly as the reward function computes it, not a
        # reconstruction: this is the function compute_rewards calls.
        #
        # One caveat on the reading: like every other column here it is sampled
        # on *pre-step* geometry -- what the policy saw -- whereas compute_rewards
        # scores the geometry the step produced, one decision step later. At 10 Hz
        # the difference is small and it does not change any comparison in the
        # table, because the trained and random columns are offset identically.
        bonuses = herd_proximity_bonuses(world)[prey]
        probe.herd_bonus.extend(bonuses.tolist())
        probe.herd_firing.extend((bonuses > 0.0).astype(float).tolist())
    if prey.size:
        # Whether encirclement was even available this step. Recorded for every live
        # Prey, including the steps where it was not, because that is the conditioning
        # fraction of the columns below.
        probe.encircle_possible.extend([float(predators.size >= 2)] * int(prey.size))
    if predators.size and prey.size:
        offsets = positions[prey][None, :, :] - positions[predators][:, None, :]
        gaps = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
        _observe_encirclement(probe, offsets, gaps)
        targets = np.argmin(gaps, axis=1)
        distinct = float(np.unique(targets).size)
        # Ungated, and normalized by the live predator count: with predators dying
        # the ceiling on the raw count falls, so the raw number is not comparable
        # across the episode while the ratio is. 1.0 means every live predator is on
        # a different prey; 1/n means all of them are on the same one.
        probe.distinct_targets.append(distinct)
        probe.distinct_per_predator.append(distinct / float(predators.size))
        probe.distinct_steps.append(int(world.step))
        if probe.wound_seen:
            probe.distinct_after_wound.append(distinct / float(predators.size))
            probe.distinct_wound_steps.append(int(world.step))
        # The Milestone 3c figure's own gate, kept so the correction is visible
        # beside what it corrects rather than only in the log.
        if prey.size == probe.full_roster:
            probe.distinct_rostered.append(distinct)
            probe.distinct_rostered_steps.append(int(world.step))
        # Cohesion under threat, as a count rather than as a weighted sum: of the
        # prey with a predator inside threat range, how many have at least one
        # ally inside the herd radius. Zero would mean the herd bonus is being
        # paid for nothing, and 1.0 that prey never face a threat alone.
        threatened = gaps.min(axis=0) <= HERD_THREAT_RADIUS
        if threatened.any() and prey.size > 1:
            ally = positions[prey][None, :, :] - positions[prey][:, None, :]
            ally_gaps = np.sqrt(np.einsum("qrd,qrd->qr", ally, ally))
            np.fill_diagonal(ally_gaps, np.inf)
            has_ally = (ally_gaps <= HERD_RADIUS).any(axis=1)
            probe.herded.extend(has_ally[threatened].astype(float).tolist())
            # The binary above saturates -- 8 prey in an 80m arena almost always
            # have someone inside 25m -- so the metre figure is the one that can
            # actually distinguish herding from chance.
            closest = ally_gaps.min(axis=1)
            probe.nearest_ally.extend(closest[threatened].tolist())
        # Prey side: distance to nearest threat, and whether its velocity points
        # away from that threat. Random drift scores 0 on average; deliberate
        # evasion scores positive.
        nearest = np.argmin(gaps, axis=0)
        for local, prey_row in enumerate(prey):
            gap = float(gaps[nearest[local], local])
            probe.prey_threat_gap.append(gap)
            if gap > NEAR_PREDATOR:
                continue
            away = positions[prey_row] - positions[predators[nearest[local]]]
            norm = np.linalg.norm(away)
            velocity = world.velocities[prey_row]
            speed = np.linalg.norm(velocity)
            if norm > 1e-6 and speed > 0.5:
                probe.flee_alignment.append(float(away @ velocity / (norm * speed)))


def run_episode(
    env: ApexMatrixEnv, probe: Probe, policies, seed: int, rng, sample: bool = False
) -> None:
    """Play one episode, recording geometry before each step and events after."""
    observations, _ = env.reset(seed=seed)
    world = env.world
    probe.wound_seen = False
    predator_slot = {
        agent_id: slot
        for slot, agent_id in enumerate(
            a for a in env.possible_agents if a.startswith(PREDATOR)
        )
    }
    # World step at which each prey first took damage, so the steps a kill took can
    # be measured. Read off the world's own attribution matrix -- the array the
    # reward split is computed from -- rather than from a re-derivation of it.
    first_damaged: dict[int, int] = {}
    # Decision step on which each ``(attacker, victim)`` pair last landed damage, so
    # a contribution inside one strike cycle of the kill can be told from one 151
    # steps earlier. Read off the same attribution matrix as everything else here.
    last_hit: dict[tuple[int, int], int] = {}
    # Landed strikes taken by each prey row over its life.
    strikes_taken: dict[int, int] = {}
    while env.agents:
        live = set(env.agents)
        if policies is None:
            actions = {
                agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                for agent_id in env.agents
            }
        else:
            actions = {}
            for team, policy in policies.items():
                subset = {
                    k: v
                    for k, v in observations.items()
                    if k in live and k.startswith(team)
                }
                actions.update(
                    policy.act_from_observations(subset, deterministic=not sample)
                )

        observe(env, probe, actions)
        for agent_id, action in actions.items():
            slot = predator_slot.get(agent_id)
            if slot is None:
                continue
            probe.triggers.live_steps[slot] += 1
            probe.triggers.trigger_steps[slot] += int(float(action[3]) > 0.5)
        # The prey that were alive going into the step; their death notices come
        # back in ``infos``.
        prey_before = world.team_rows(PREY).copy()
        attribution_before = world.damage_dealt.copy()

        observations, _, _, _, infos = env.step(actions)

        # Attribution credited this step, and how much standing attribution healing
        # retired. Only decreases are counted as healing: a strike raises a cell and
        # ``_decay_attribution`` is the only thing that lowers one.
        probe.attributed += sum(float(i["damage_dealt"]) for i in infos.values())
        movement = world.damage_dealt - attribution_before
        probe.decayed += float(-movement[movement < 0.0].sum())
        for attacker, victim in np.argwhere(movement > 1e-9):
            last_hit[(int(attacker), int(victim))] = int(world.step)
            strikes_taken[int(victim)] = strikes_taken.get(int(victim), 0) + 1
            # R4. Latched, not read back off ``damage_dealt``: attribution decays as
            # a victim heals, so ``damage_dealt.any()`` returns to False and would
            # re-close the very gate this column exists to open.
            probe.wound_seen = True

        # The R3 off-cooldown predicate, checked against the arena instead of
        # assumed. Predators that starved during this step are dropped:
        # ``_mark_starvation`` runs before ``_resolve_triggers``, so their pull is
        # discarded even though they were alive when the policy made it.
        expected = {row for row in probe.pending_pulls if world.alive[row]}
        strikes = detect_strikes(world, infos)
        # Milestone 3d: an off-cooldown pull can also be refused for want of
        # energy, and that cannot be predicted from pre-step state -- the
        # physiology drain runs before the trigger gate, so the energy the arena
        # tests is up to ``_max_step_drain`` below what was read here. The equality
        # is therefore replaced by three assertions that between them pin the same
        # predicate, and by the count of what the price refused. That count is the
        # quantity which separates "swung less" from "was not allowed to swing",
        # and without it a fall in attempts is uninterpretable.
        assert set(strikes) <= expected, (
            "the arena resolved a strike the off-cooldown predicate did not "
            f"predict: {sorted(set(strikes) - expected)}"
        )
        refused = expected - set(strikes)
        cost = env.metabolism.strike_energy_cost
        slack = _max_step_drain(env.metabolism)
        for row in refused:
            assert probe.pending_energy[row] < cost + slack, (
                "an off-cooldown pull was refused by something other than the swing "
                f"price: row {row} held {probe.pending_energy[row]:.3f} energy "
                f"against a price of {cost}"
            )
        for row in expected:
            if probe.pending_energy[row] >= cost + slack:
                assert row in strikes, (
                    "a pull that was off cooldown and could certainly afford the "
                    f"price did not resolve: row {row} held "
                    f"{probe.pending_energy[row]:.3f} energy against {cost}"
                )
        assert cost > 0.0 or not refused, (
            "a free swing was refused, so the control arm is not the pre-Milestone-3d "
            f"arena after all: rows {sorted(refused)}"
        )
        probe.refused_pulls += len(refused)
        for row, hit in strikes.items():
            slot = predator_slot[world.agent_ids[row]]
            probe.triggers.attempts[slot] += 1
            probe.triggers.hits[slot] += int(hit)
        probe.captures += sum(int(i["captures"]) for i in infos.values())
        probe.credit_paid += sum(float(i["capture_credit"]) for i in infos.values())
        probe.strikes_landed += sum(
            1 for i in infos.values() if float(i["damage_dealt"]) > 0.0
        )
        probe.grazes += sum(1 for i in infos.values() if i["grazed"])
        probe.predations += sum(1 for i in infos.values() if i["captured"])
        for agent_id, info in infos.items():
            if info["starved"]:
                team = PREDATOR if agent_id.startswith(PREDATOR) else PREY
                probe.starvations[team] += 1

        # Prey that died **of predation**, read from each victim's own death notice
        # rather than from liveness. ``~alive`` also catches the prey that starved,
        # and a starved prey has no killers, no first wound and nobody in strike
        # range -- so averaging over it drags every pack-hunting figure toward zero.
        # It is what made "killers per kill" read 0.60 when its floor is 1, and it
        # was already diluting ``preds near victim`` and ``capture-food gap m``
        # before this milestone: at ~2 starvations to ~1.3 kills per episode, more
        # than half of every one of those means was contributed by deaths no
        # predator was involved in.
        killed = np.array(
            [
                row
                for row in prey_before
                if infos.get(world.agent_ids[row], {}).get("captured")
            ],
            dtype=np.int64,
        )
        assert int(killed.size) == sum(
            1 for i in infos.values() if i["captured"]
        ), "a captured prey was missed by the death-cause filter"
        predators = world.team_rows(PREDATOR)
        for victim in killed:
            # Positions **after** the step, which is where the strike actually
            # resolved: physics integrates first and triggers resolve afterwards, so
            # the pre-step positions this used to read were a decision step early --
            # up to 1.2 m of travel against a 5 m strike range.
            victim_at = world.positions[victim]
            # How many distinct predators actually damaged it: the direct measure of
            # pack hunting, and the quantity the capture reward was split over.
            standing = np.flatnonzero(world.damage_dealt[:, victim] > 0.0)
            contributors = int(standing.size)
            assert contributors >= 1, "a prey died of predation with no damage on it"
            probe.killers_per_victim.append(contributors)
            probe.strikes_per_victim.append(int(strikes_taken.get(int(victim), 0)))
            # Of those, the ones whose damage landed inside one strike cycle of the
            # kill: converging, rather than taking turns fifteen seconds apart.
            probe.killers_within_cycle.append(
                int(
                    sum(
                        int(world.step) - last_hit[(int(row), int(victim))]
                        <= STRIKE_COOLDOWN_STEPS
                        for row in standing
                    )
                )
            )
            # Of the standing contributors, the ones still alive to be paid. Nothing
            # kills a Predator after the strikes resolve -- ``_mark_starvation`` runs
            # earlier in the same step and starvation is the only thing that can kill
            # one -- so ``alive`` read here is ``alive`` as ``_apply_damage`` saw it.
            paid = standing[world.alive[standing]]
            assert paid.size >= 1, (
                "a prey died of predation with no living contributor to pay, which the "
                "arena itself refuses"
            )
            probe.paid_per_victim.append(int(paid.size))
            if paid.size >= 2:
                # The same renormalization the payout uses: share of the damage held by
                # the living, which is what decides who is paid and what a floor would
                # have to be compared against.
                shares = world.damage_dealt[paid, victim].astype(np.float64)
                shares /= shares.sum()
                stale = [
                    int(world.step) - last_hit[(int(row), int(victim))]
                    > STRIKE_COOLDOWN_STEPS
                    for row in paid
                ]
                probe.shared_paid_victims += 1
                probe.shared_paid_stale += int(any(stale))
                for rank in np.argsort(-shares)[1:]:
                    probe.minor_paid_share.append(float(shares[rank]))
                    probe.minor_paid_stale.append(int(stale[rank]))
            # Steps from the first wound to the death. Zero when a pack emptied it in
            # one step; STRIKE_COOLDOWN_STEPS per extra swing for a lone hunter.
            probe.kill_duration.append(
                int(world.step) - first_damaged.get(int(victim), int(world.step))
            )
            if predators.size:
                gaps = np.linalg.norm(world.positions[predators] - victim_at, axis=1)
                probe.converging_on_victim.append(int(np.sum(gaps <= CONVERGE_RADIUS)))
                in_reach = int(np.sum(gaps <= STRIKE_RANGE))
                assert in_reach >= 1, "nobody was in reach of a prey that was struck"
                probe.in_strike_range_of_kill.append(in_reach)
            if world.food_positions.size:
                probe.capture_food_gap.append(
                    float(
                        np.min(np.linalg.norm(world.food_positions - victim_at, axis=1))
                    )
                )
        # Recorded after the kill bookkeeping above, so a prey first wounded and
        # killed on the same step reports a duration of zero rather than being
        # silently skipped.
        for prey_row in prey_before:
            row = int(prey_row)
            if row not in first_damaged and world.damage_dealt[:, row].sum() > 0.0:
                first_damaged[row] = int(world.step)

    probe.lengths.append(int(world.step))
    for team in (PREDATOR, PREY):
        rows = world.team_rows(team, alive_only=False)
        survivors = rows[world.alive[rows]]
        probe.survivors[team].append(int(survivors.size))
        probe.survivor_energy[team].extend(world.energy[survivors].tolist())
    # Milestone 8.3. The episode boundary is where a slot's own mean becomes a cell of
    # the variance decomposition and where each pair's overlap window is finally known,
    # so this call is not bookkeeping -- omitting it makes every slot column read as a
    # single unfinished episode.
    probe.slots.close_episode()
    probe.episodes += 1


def build_env(run: str, render: bool = False) -> ApexMatrixEnv:
    """Return an arena matching the run's own config, in all six blocks it resolves.

    The six are ``env``, ``metabolism``, ``traits``, ``carcass``, ``identity`` and
    ``reproduction``. ``ppo`` is deliberately not among them: nothing here builds a
    network, so this function never calls ``resolve_ppo_config``.

    Traits matter here for the same reason metabolism does: a policy trained where
    Prey outran it, stepped through an arena where they do not, is being measured in a
    world it never saw. A run predating Milestone 5 resolves to the shared ceiling and
    no hiding, which is the arena it actually trained in; see
    :func:`~src.visualization.run_loader.resolve_traits_config`. The carcass rule is
    the same case one milestone later, and it is the difference between the Milestone
    7 arms and every arm before them, so resolving it per run is what keeps the
    reference column a measurement of the reference arena. Identity is the same case
    again in Milestone 8, and it is resolved here rather than defaulted for the reason
    the Milestone 7 audit found the hard way: **this line was the one whose failure mode
    was a fake success.** Replacing ``carcass=resolve_carcass_config(run)`` with
    ``carcass=None`` left 307 tests green while the probe measured every arm under the
    wrong reward rule and both discriminator clauses fired.

    **Five of the six are pinned by
    ``test_the_probe_replays_each_arm_in_its_own_arena_and_not_the_shipped_one``**, each
    on a run whose block differs from the shipped default -- the only way such a test
    can fail. Those five are ``carcass``, ``traits``, ``metabolism``, ``identity`` and
    ``env``. **``env`` is the fifth and it went unpinned the longest**: every arm
    that test named shared ``env`` with ``configs/default.yaml``, so resolving the block
    and defaulting it were the same operation, and replacing this call with the shipped
    block left a suite of 430 tests reporting green. Closed by
    committing ``m4_time_t400`` -- ``max_cycles`` 400 against the shipped 200 -- and
    asserting ``environment.max_cycles``.

    The sixth, ``reproduction``, is pinned separately, by
    ``test_the_probe_replays_each_arm_in_its_own_reproduction_setting`` in
    ``tests/test_m9_reproduction.py``, against a synthetic run rather than a fixture.
    """
    config = resolve_env_config(run)
    return ApexMatrixEnv(
        num_predators=config.num_predators,
        num_prey=config.num_prey,
        num_obstacles=config.num_obstacles,
        num_food=config.num_food,
        max_cycles=config.max_cycles,
        arena_size=config.arena_size,
        render_mode="rgb_array" if render else None,
        metabolism=resolve_metabolism_config(run),
        traits=resolve_traits_config(run),
        carcass=resolve_carcass_config(run),
        identity=resolve_identity_config(run),
        reproduction=resolve_reproduction_config(run),
    )


def uniform_reference(run: str) -> float:
    """Mean distance from a uniform random point to the nearest food node.

    The null model for "camping the food": without it, a 9 m predator-to-food gap
    is a number with nothing to be smaller than.
    """
    config = resolve_env_config(run)
    rng = np.random.default_rng(0)
    gaps = []
    for seed in EVAL_SEEDS:
        env = build_env(run)
        env.reset(seed=seed)
        points = rng.uniform(0.0, config.arena_size, size=(4000, 2)).astype(np.float32)
        offsets = env.world.food_positions[None, :, :] - points[:, None, :]
        gaps.append(
            np.sqrt(np.einsum("pfd,pfd->pf", offsets, offsets)).min(axis=1).mean()
        )
    return float(np.mean(gaps))


def uniform_separation_reference(run: str, count: int) -> float:
    """Mean pairwise separation of ``count`` uniform random points in the arena.

    The null for both separation figures. The random-*action* column is not this:
    a random policy barely leaves spawn, so it can look clustered for reasons that
    have nothing to do with herding. 0.5214 * side is the analytic value for a
    square; this is measured so the number in the table is the one the code
    produced.
    """
    config = resolve_env_config(run)
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(400):
        points = rng.uniform(0.0, config.arena_size, size=(count, 2)).astype(np.float32)
        gaps.extend(_upper_pairwise(points))
    return float(np.mean(gaps))


def uniform_nearest_reference(run: str, count: int) -> float:
    """Mean nearest-neighbour distance among ``count`` uniform points in the arena.

    The geometric null for ``nearest ally m``. Grouping has to be measured against
    this rather than against zero: with 8 agents in an 80 m square the nearest one
    is close by construction.
    """
    config = resolve_env_config(run)
    rng = np.random.default_rng(0)
    closest = []
    for _ in range(400):
        points = rng.uniform(0.0, config.arena_size, size=(count, 2)).astype(np.float32)
        offsets = points[None, :, :] - points[:, None, :]
        gaps = np.sqrt(np.einsum("qrd,qrd->qr", offsets, offsets))
        np.fill_diagonal(gaps, np.inf)
        closest.extend(gaps.min(axis=1).tolist())
    return float(np.mean(closest))


def uniform_encirclement_reference(run: str, draws: int = 400) -> dict[str, float]:
    """Return the encirclement figures of uniformly scattered agents in this arena.

    The geometric null for :func:`_observe_encirclement`, and it is a different question
    from the random-*action* control: a random policy barely leaves spawn, so its
    bearings are not isotropic, while these are as isotropic as a square arena allows.
    Two independent uniform bearings separate by 90 degrees in expectation and exceed 90
    degrees half the time, so a measured value near 90/0.5 says the geometry is doing
    the work; the arena's walls pull both down, which is exactly why it is measured here
    rather than quoted as 90.

    Computed by the same function the arena's own samples go through, so the null and
    the measurement cannot drift apart.
    """
    config = resolve_env_config(run)
    rng = np.random.default_rng(0)
    probe = Probe(config.num_predators, config.num_prey)
    for _ in range(draws):
        predators = rng.uniform(
            0.0, config.arena_size, size=(config.num_predators, 2)
        ).astype(np.float32)
        prey = rng.uniform(0.0, config.arena_size, size=(config.num_prey, 2)).astype(
            np.float32
        )
        offsets = prey[None, :, :] - predators[:, None, :]
        gaps = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
        _observe_encirclement(probe, offsets, gaps)
    reading = probe.summary()
    return {
        "encircle spread deg": reading["encircle spread deg"],
        "share of pairs >90 deg": reading["share of pairs >90 deg"],
        "encircled prey frac": reading["encircled prey frac"],
        "pairs": float(len(probe.encircle_spread)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the probe."""
    parser = argparse.ArgumentParser(description="Measure what a trained policy does.")
    parser.add_argument(
        "--run",
        default=RUN,
        help="Run directory holding checkpoint.pt.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=len(list(EVAL_SEEDS)),
        help="Held-out layouts to measure, from the evaluation seed band.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print trained-versus-random behaviour on identical held-out layouts."""
    arguments = build_arg_parser().parse_args(argv)
    run = arguments.run
    seeds = [EVAL_SEEDS.start + index for index in range(arguments.episodes)]
    policies = load_team_policies(run)
    config = resolve_env_config(run)
    modes = (
        # The regime summary.json's captures/ep is actually measured in:
        # MAPPOTrainer._run_episode calls policy.act() with the default
        # deterministic=False, for evaluation as well as for rollouts.
        ("trained/sampled", policies, True),
        # The viewer's own default.
        ("trained/det", policies, False),
        ("random", None, False),
    )
    results = {}
    for label, acting, sample in modes:
        # Seed torch too: without it the sampled column is a different draw on
        # every invocation, and the numbers quoted from it cannot be reproduced.
        torch.manual_seed(0)
        env = build_env(run)
        probe = Probe(config.num_predators, config.num_prey)
        rng = np.random.default_rng(0)
        for seed in seeds:
            run_episode(env, probe, acting, seed, rng, sample=sample)
        results[label] = probe.summary()
        env.close()

    labels = [label for label, _, _ in modes]
    print(f"{run}: {len(seeds)} held-out layouts, arena {config.arena_size} m")
    print(f"metabolism {resolve_metabolism_config(run)}")
    header = "".join(f"{label:>16s}" for label in labels)
    print(f"{'metric':22s}{header}")
    for key in results[labels[0]]:
        row = "".join(f"{results[label][key]:16.3f}" for label in labels)
        print(f"{key:22s}{row}")
    print(
        f"\nnull model, uniform point to nearest food: "
        f"{uniform_reference(run):.2f} m  (MAX_SPEED {MAX_SPEED}, "
        f"CONSUME_RANGE {CONSUME_RANGE}, STRIKE_RANGE {STRIKE_RANGE})"
    )
    print(
        f"null model, uniform pairwise separation: "
        f"{uniform_separation_reference(run, config.num_predators):.2f} m at "
        f"{config.num_predators} predators, "
        f"{uniform_separation_reference(run, config.num_prey):.2f} m at "
        f"{config.num_prey} prey"
    )
    print(
        f"null model, uniform nearest neighbour: "
        f"{uniform_nearest_reference(run, config.num_predators):.2f} m at "
        f"{config.num_predators} predators, "
        f"{uniform_nearest_reference(run, config.num_prey):.2f} m at "
        f"{config.num_prey} prey"
    )
    geometric = uniform_encirclement_reference(run)
    print(
        f"null model, uniform encirclement inside {ENCIRCLE_RADIUS:.0f} m: spread "
        f"{geometric['encircle spread deg']:.2f} deg, share >"
        f"{WIDE_SPREAD_DEG:.0f} deg {geometric['share of pairs >90 deg']:.4f}, "
        f"prey encircled {geometric['encircled prey frac']:.4f} over "
        f"{geometric['pairs']:.0f} pair-observations"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
