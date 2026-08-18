"""Milestone 4: does coordination need TIME? The instrument, and its own premise check.

Packs have not emerged across three attempts. "Predators cannot aim" is weakened,
"a free trigger has no reason to be gated" is supported and fixed, and "not enough
time" is untested. This measures the third.

**The trap this report exists to avoid is arithmetic.** The metabolic clock is set
against a 20 second episode: a Predator that moves throughout must earn
``(base_drain + move_drain) x seconds - 100`` energy, which is 90 at the default and
about 1.62 kills against the 55.7 a kill is measured to bank and a per-capita Prey
supply of exactly 2. Lengthen the episode at the same rates and the requirement grows
with it -- 280 energy and 5.03 kills at 400 steps -- which puts a naively lengthened arm
**past** the worst level of the tuning map's sharpest dial. ``base_drain`` 16.0 needed
4.49 kills and left 0.000 of 4 Predators alive with zero variance across three seeds;
naive lengthening asks for 5.03. It would starve and say nothing about time.

So every arm on the axis holds the energy requirement at 90 and moves only the number
of decisions, and ``naive400`` is the control on that arithmetic: 400 steps at the
unrescaled default. It is trained and read **first**, because if it does not starve the
arithmetic is wrong and every other arm is mis-specified.

**Two confounds that would silently ruin the comparison, and what is done about each.**

1. *Training budget.* Steps per iteration is ``episodes_per_iteration x max_cycles``, so
   a longer arm would otherwise get more data as well as more time. The number of
   policy updates is held at 80 exactly and ``episodes_per_iteration`` is chosen to
   bring total environment steps as close to the reference's 80,000 as integers
   allow. :func:`budget` prints the residual and its direction, and it is
   deliberately **not monotone in episode length** -- see that function.
2. *Denominators.* A longer episode inflates every per-episode total by the length
   ratio. Rates are therefore reported per 1,000 live Predator-steps or per 200
   decision steps (one default-length episode), per-episode totals are kept beside
   them rather than instead of them, and roster quantities -- survivors of 4,
   starvations of 4 -- are left per episode because their denominator is a fixed
   roster and does not move. **The two return columns are per-episode sums as well**
   -- undiscounted, accumulated over whatever length the arm was given -- so they
   scale with the episode exactly as the event counts do, and the roster exemption
   does not cover them. That was got wrong once here: the first reading of these arms
   argued a prey return rising 11.4 -> 23.3 end to end, which is a length artifact
   that reverses per unit of time. Every return column is now printed twice, per
   episode and per 200 nominal decision steps, and only the second may be quoted
   across arms.

**One thing this report will not do.** It will not read a rise in the *raw* killers per
kill as evidence. That figure counts a Predator whose damage the victim healed off
entirely, and a longer episode gives more room for exactly that scattered lone wounding.
The within-cycle figure is the discriminator, both are printed, and the gap between them
is printed as the excess over the floor of 1 that either can read.

Run: ``python -m scripts.m4_time_report`` for every arm on disk, or
``python -m scripts.m4_time_report --tags naive400 t200`` for a subset.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from scripts.m3d_cost_report import CONTROL_DRAWS
from scripts.m3d_cost_sweep import (
    BASE_CONFIG,
    ITERATIONS,
    PARAMETERS,
    SEEDS,
    check_reference_arm,
)
from scripts.tuning_report import (
    HEADLINE,
    _read_summary,
    add,
    direction,
    probe_counts,
    read_level,
)
from scripts.viewer_behaviour_probe import (
    EVAL_SEEDS,
    Probe,
    build_env,
    run_episode,
    uniform_separation_reference,
)
from src.algorithms.mappo import TrainerConfig
from src.envs.core_env import (
    DT,
    FRAME_SKIP,
    MAX_ENERGY,
    MAX_HEALTH,
    MetabolismConfig,
)
from src.visualization.run_loader import resolve_env_config

TIME = PARAMETERS["time"]
STEP_SECONDS = FRAME_SKIP * DT
# The energy requirement every arm on the axis is solved to hold, and the reference
# arm's training budget in environment steps. Both are the committed default's.
DEFAULT_NEED = 90.0
DEFAULT_TRAIN_STEPS = 80_000
# Energy a kill actually banks, against a nominal capture_energy of 70: the payout is
# capped at MAX_ENERGY and only ~80% of nominal is ever credited. Measured by
# scripts/m3d_swing_value.py, over the capture_energy sweep.
REALIZED_KILL_ENERGY = 55.7
# Past this length the solved base_drain falls to rest_regen and MetabolismConfig
# refuses it, because resting must slow starvation and never prevent it.
CEILING_STEPS = 633
# The columns the discriminator is read off, fixed before the runs existed. Nothing
# else in this report may be quoted as the finding.
DISCRIMINATOR = (
    "killers/kill (cyc)",
    "killers/kill (raw)",
    "multi-killer victims",
    "share of victims 2+",
    "pred-pred sep m",
)
# What a longer episode changes the denominator of, printed as a rate and as a total so
# the pair can be compared.
RATES = (
    "attempts/1k pred-steps",
    "strikes/1k pred-steps",
    "kills/200 steps",
    "grazes/1k prey-steps",
    "hit rate",
    "discipline",
    "discipline/control",
    "pred stalled frac",
    # Measured at the threshold the arena's own metabolic rest branch keys on,
    # ``core_env.MOVING_SPEED_EPS``, which is 5x stricter than the column above it.
    # The column above answers "how slow did the policy get"; only this one answers
    # "was resting ever charged as resting", which is the question the idling
    # loophole these arms cannot avoid is actually asked at.
    "pred rest-branch frac",
    "pred speed m/s",
)
TOTALS = ("attempts/ep", "strikes landed/ep", "wounds/ep", "strikes per victim")


def arithmetic() -> None:
    """Print the premise every arm rests on, before any run is read.

    The calculation these arms were specified from had been wrong twice on the same
    afternoon -- once scaling ``base_drain`` proportionally instead of solving for a
    constant requirement, once forgetting that the starting 100 energy is a fixed
    offset that does not scale. So it is recomputed here from
    ``MetabolismConfig``'s own rates and printed beside what each arm was declared at.
    ``tests/test_m4_time.py`` asserts the same thing against the arena, by driving a
    Predator through real steps.
    """
    m = MetabolismConfig()
    # Seconds of health a starving agent has left once its energy hits zero. An
    # ABSOLUTE duration -- see the death-fraction note under the table.
    grace = MAX_HEALTH / m.starvation_health_drain
    deaths: list[tuple[str, float]] = []
    print("=== the premise: the energy task, recomputed rather than quoted ===")
    print(
        "  A Predator that moves throughout must eat "
        "(base_drain + move_drain) x seconds - 100 energy. The starting stock is a "
        "FIXED offset: it does not scale with the episode, and dropping it is what "
        "turns a constant task into one that grows with length."
    )
    print(
        f"  rates: base_drain swept, move_drain {m.move_drain}, rest_regen "
        f"{m.rest_regen}, capture_energy {m.capture_energy} nominal and "
        f"{REALIZED_KILL_ENERGY} banked; one decision step is {STEP_SECONDS} s"
    )
    print()
    print(
        f"{'arm':>10}{'steps':>7}{'sec':>7}{'base_drain':>11}{'move need':>10}"
        f"{'kills@70':>9}{'kills@55.7':>11}{'grazes@55':>10}{'rest need':>10}"
        f"{'idle E ends':>12}"
    )
    for values in TIME.levels:
        steps, base, _ = values
        seconds = steps * STEP_SECONDS
        need = (base + m.move_drain) * seconds - MAX_ENERGY
        rest = (base - m.rest_regen) * seconds - MAX_ENERGY
        # Where an idle Predator's energy runs out, as a fraction of the episode. Above
        # 1.0 it never runs out and standing still survives to truncation.
        rest_rate = base - m.rest_regen
        empty = MAX_ENERGY / (rest_rate * seconds) if rest_rate > 0 else float("inf")
        # Where a full-thrust unfed Predator DIES, as a fraction of the episode.
        # Not the same event as its energy running out, and not constant across the
        # arms even though the energy requirement is: the grace after exhaustion is
        # an absolute duration and shrinks as a share of a longer episode.
        deaths.append(
            (TIME.tag(values), (MAX_ENERGY / (base + m.move_drain) + grace) / seconds)
        )
        print(
            f"{TIME.tag(values):>10}{steps:7d}{seconds:7.1f}{base:11.3f}{need:10.2f}"
            f"{need / m.capture_energy:9.2f}{need / REALIZED_KILL_ENERGY:11.2f}"
            f"{need / m.graze_energy:10.2f}{rest:10.2f}"
            f"{('never' if empty > 1.0 else format(empty, '.0%')):>12}"
        )
    roster = TrainerConfig.load(BASE_CONFIG).env
    supply = roster.num_prey / roster.num_predators
    print(
        f"  per-capita Prey supply is exactly {supply:.1f} kills. Every arm on the "
        f"axis holds the requirement at {DEFAULT_NEED:.0f} energy; the residual from "
        "rounding base_drain to three decimals is at most 0.02 energy, 0.02% of it."
    )
    print(
        f"  THE CEILING IS {CEILING_STEPS} STEPS. base_drain = 190/seconds - 1.5 falls "
        f"to rest_regen = {m.rest_regen} at 63.33 s, and MetabolismConfig refuses "
        "rest_regen >= base_drain because resting must slow starvation and never "
        f"prevent it. {CEILING_STEPS} steps needs 1.50158 and loads; one more "
        "needs 1.49685 and is refused, as is the 0.875 an 800 step episode would need. "
        "Lowering rest_regen would delete the property the guard protects."
    )
    print(
        "  WHAT IS NOT HELD CONSTANT, and a null result has to be read against it: "
        "matching the moving cost INVERTS the idling one. An idle Predator spends its "
        "whole stock by 77% of the default episode and never spends it at 400 or 600 "
        "steps, so the lengthened arms hand the Predator team a survivable idle "
        "strategy the default does not have. No pair of the permitted dials can hold "
        "both costs constant -- at 600 steps it would need rest_regen = -0.5 -- so it "
        "is measured instead: see the stalled and rest-branch columns per arm, and "
        "note which threshold each is measured at -- the loophole lives at "
        "MOVING_SPEED_EPS, and a Predator above it is charged the moving rate."
    )
    print(
        "  NOR IS THE FRACTION OF AN EPISODE A PREDATOR SURVIVES WITHOUT EATING, "
        "which is a different quantity from the line above: that one is about "
        "idling, this one is about hunting at full effort and finding nothing. "
        "Energy EXHAUSTION is held constant by construction, at "
        f"{MAX_ENERGY / (DEFAULT_NEED + MAX_ENERGY):.1%} of the episode at every arm "
        "on the axis, because that is what holding the requirement constant means. "
        f"DEATH is not: the post-exhaustion grace is {MAX_HEALTH:.0f} health at "
        f"{m.starvation_health_drain:.0f}/s = {grace:.2f} s, an ABSOLUTE "
        f"{grace / STEP_SECONDS:.0f} decision steps at every arm, so as a fraction "
        "of the episode it shrinks: "
        + ", ".join(f"{tag} {frac:.1%}" for tag, frac in deaths)
        + ". Computed from the rates: the arena resolves death at tick granularity "
        "and reads within one decision step of these, 139 of 200 at the default, "
        "which is the figure MetabolismConfig's own docstring records. It is a third "
        "thing the match does not hold constant, it is small, and it points the SAME "
        "way as any fall in Predator viability these arms show -- so the constancy of "
        "the exhaustion fraction cannot be used to dismiss one."
    )
    print(
        "  The requirement is symmetric across the teams, because both burn the same "
        "rates: 'grazes@55' is what a Prey must eat over the same episode at the "
        "nominal graze_energy, and the cap makes the real figure worse. So a naively "
        "lengthened arm is not a Predator-only trap -- it is past the cliff for both "
        "teams, which is Milestone 3a's mutual starvation in a new costume."
    )
    print(
        "  Nor is the ecosystem's difficulty held constant. The Prey roster is fixed "
        f"at {roster.num_prey}, so a longer arm gives the same 1.62 kills that much "
        "longer to be found in, and "
        "food throughput over an episode scales with its length. Both teams get an "
        "easier life; that is a property of the treatment, not a defect in it, and it "
        "is why kills per episode is reported beside kills per 200 steps."
    )


def budget(levels: list[dict]) -> None:
    """Print the training budget each arm actually got, and which way it biases.

    Steps per iteration is ``episodes_per_iteration x max_cycles``, so holding the
    episode count fixed would have handed a 600 step arm three times the data as well as
    three times the time, and the result would be uninterpretable. The number of policy
    updates is the optimization budget and is held at exactly
    :data:`~scripts.m3d_cost_sweep.ITERATIONS`; the step count is held as close to the
    reference's as integer episode counts allow.

    **The residual is deliberately not monotone in episode length.** t400 takes the low
    side of a tie -- 2 episodes at -20% against 3 at +20%, equally far from the target
    -- so the budget across the axis goes -10%, -20%, +20% while the length goes up
    throughout. A coordination figure that rose monotonically with length therefore
    cannot be explained by a monotone rise in training data, and any rise at t400 in
    particular happened on **less** data than the reference had. The direction of the
    remaining bias is stated per arm rather than waved at: an arm above 100% could be
    better trained than the reference and an arm below it worse.

    t600 is the one arm with no good integer: 2 episodes is +20% and 1 episode is -40%,
    and one episode per policy update would also make every gradient a single layout
    rather than an average of several, which is a change in kind and not only in size.
    +20% was chosen for that reason and is the only arm where the budget bias points the
    same way as the hypothesis.
    """
    print()
    print("=== the training budget, held at 80 policy updates ===")
    print(
        f"{'arm':>10}{'eps/iter':>9}{'steps/iter':>11}{'nominal':>9}{'vs ref':>8}"
        f"{'actual/seed':>26}{'actual':>9}{'of nominal':>11}"
    )
    for level in levels:
        steps, _, eps = level["values"]
        nominal = ITERATIONS * eps * steps
        actual = [_read_summary(run)["train_env_steps"] for run in level["runs"]]
        pooled = float(np.mean(actual))
        print(
            f"{level['tag']:>10}{eps:9d}{eps * steps:11d}{nominal:9d}"
            f"{nominal / DEFAULT_TRAIN_STEPS - 1.0:+8.1%}"
            f"{'  '.join(str(value) for value in actual):>26}{pooled:9.0f}"
            f"{pooled / nominal:11.1%}"
        )
    print(
        "  'actual' is below 'nominal' by however often an episode ended early because "
        "every agent was dead, which is itself a reading: an arm that empties the "
        "arena cannot spend its budget. The reference arm recorded 79,578 of 80,000."
    )


def control_probes_by_draw(level: dict) -> list[Probe]:
    """Return one uniform-random probe per control draw, unreduced.

    The draws :func:`control_by_draw` reduces to a ratio, kept as probes so a caller can
    ask a *different* question of the same episodes. Milestone 8.3 needs one: its
    per-slot readings are per-(episode, slot) cells, a pooled control holds five draws'
    worth of them, and an eta-squared over 240 cells is not the same null as one over
    the 48 an arm-seed supplies -- measured through this code over 3,000 noise draws,
    0.0128 against 0.0638. Reading the draws separately gives a control at the size of
    the arm-seed it is put beside.

    The sequence is exactly ``scripts/m3d_cost_report.collect_control``'s -- one env
    built once, ``torch.manual_seed(0)``, then draw ``d`` over
    ``np.random.default_rng(d)`` on the same held-out layouts -- so these accumulators
    sum to that function's single pooled probe rather than being a second measurement of
    it. Milestone 8.3 asserts that partition on the slot cells;
    :func:`control_by_draw` asserts it on the ratio.
    """
    config = resolve_env_config(level["runs"][0])
    torch.manual_seed(0)
    env = build_env(level["runs"][0])
    probes: list[Probe] = []
    for draw in range(CONTROL_DRAWS):
        probe = Probe(config.num_predators, config.num_prey)
        rng = np.random.default_rng(draw)
        for seed in EVAL_SEEDS:
            run_episode(env, probe, None, seed, rng, sample=True)
        probes.append(probe)
    env.close()
    return probes


def control_by_draw(
    level: dict,
    numerator: str = "separation_sum",
    denominator: str = "separation_n",
) -> tuple[list[float], dict[str, float]]:
    """Return the random control's per-draw ratio and its pooled counters.

    The control is re-measured at **every** arm, because a uniform-random policy's own
    separation moves with episode length -- random actions diffuse further in 600 steps
    than in 200 -- so carrying the reference arm's control across would credit that
    diffusion to the treatment.

    Its **spread** is what the discriminator needs: "separation falls below its control
    by more than the control's own spread" is not a statement one control number can
    settle. The draws are the same five ``scripts/m3d_cost_report.collect_control``
    pools into one probe, decomposed one draw per probe by
    :func:`control_probes_by_draw`, and :func:`discriminator` asserts that the
    decomposition reproduces that pooled figure rather than being a second measurement
    of it.

    Args:
        level: A report level, naming the run whose arena and layouts the control uses.
        numerator: Counter from :func:`~scripts.tuning_report.probe_counts` to sum.
        denominator: Counter to divide it by. The pair defaults to Predator-Predator
            separation, which is what Milestone 4 asks for. Milestone 6 asks this same
            function for its encirclement spread, because "above the control by more
            than the control's own spread" is the same question about another column and
            deserves the same instrument rather than a second one.
    """
    means: list[float] = []
    pooled: dict[str, float] | None = None
    for probe in control_probes_by_draw(level):
        counts = probe_counts(probe)
        pooled = counts if pooled is None else add(pooled, counts)
        means.append(counts[numerator] / counts[denominator])
    assert pooled is not None
    return means, pooled


def per_arm(level: dict) -> None:
    """Print one arm per seed: the ecosystem, then behaviour as rates and as totals.

    Per seed always. The pooling convention is stated once here and is the same one the
    tuning map uses: ecosystem columns are per-episode means over the 30 held-out
    layouts each seed runs, and all three seeds run the identical 30, so mean-of-seeds
    and pooled are the same arithmetic. Behavioural ratios are pooled into one numerator
    and one denominator, because the three seeds contribute wildly unequal samples -- a
    seed that kills 13 Prey supplies a third of the victims of one that kills 38 -- and
    the pooled row is therefore **not** the mean of the per-seed values printed beside
    it.
    """
    steps, base, eps = level["values"]
    print()
    print(
        f"=== {level['tag']}: {steps} steps, base_drain {base}, "
        f"{eps} episodes/iteration, {'ON AXIS' if level['on axis'] else 'CONTROL'} ==="
    )
    for key in HEADLINE + ("episode length",):
        values = [reading[key] for reading in level["trained"]]
        control = [reading[key] for reading in level["control"]]
        readings = "  ".join(f"{value:8.3f}" for value in values)
        print(
            f"  {key:18s}{readings}   mean {float(np.mean(values)):8.3f}  range "
            f"{float(np.ptp(values)):6.3f}   random {float(np.mean(control)):8.3f}"
        )
    # What each trained policy is worth over the uniform-random control on the same
    # layouts, per team. This is the column that answers who the extra time went to: a
    # longer episode is more steps for both policies, and the two teams do not have to
    # benefit equally. Prey collect a dense grazing and survival signal; a predator's
    # reward is carried by a rare kill.
    for team, key in (("pred", "pred return"), ("prey", "prey return")):
        gaps = [
            trained[key] - control[key]
            for trained, control in zip(level["trained"], level["control"])
        ]
        readings = "  ".join(f"{value:8.3f}" for value in gaps)
        print(
            f"  {team + ' over random':18s}{readings}   mean "
            f"{float(np.mean(gaps)):8.3f}  range {float(np.ptp(gaps)):6.3f}"
        )
    # The same four columns per unit of time, and this is the block a cross-arm
    # argument about either return has to be made from. Both returns are
    # undiscounted per-episode sums, so a longer arm inflates them by the length
    # ratio for free -- the same denominator defect the behavioural columns are
    # divided out for, on a column the roster exemption does not cover.
    #
    # NOMINAL steps, i.e. ``max_cycles``, not the realized mean episode length. On
    # the axis the two differ by at most 1.6%, because those episodes run to
    # truncation; they differ by a fifth in the random control, which empties the
    # arena early. A control that dies at step 490 of 600 and earns nothing over the
    # remaining 110 is worth less over the time it was given, which is a fact about
    # the control rather than a denominator to be normalized away -- dividing each
    # phase by its own realized length would credit it for dying.
    ratio = 200.0 / steps
    print("  -- the same returns per 200 nominal decision steps --")
    for team, key in (("pred", "pred return"), ("prey", "prey return")):
        gaps = [
            trained[key] - control[key]
            for trained, control in zip(level["trained"], level["control"])
        ]
        for label, values in (
            (f"{team} return/200", [reading[key] for reading in level["trained"]]),
            (f"{team} over rand/200", gaps),
        ):
            scaled = [value * ratio for value in values]
            readings = "  ".join(f"{value:8.3f}" for value in scaled)
            print(
                f"  {label:18s}{readings}   mean {float(np.mean(scaled)):8.3f}"
                f"  range {float(np.ptp(scaled)):6.3f}"
            )
    if "behaviour" not in level:
        # --no-probe: only what is on disk. Said out loud rather than left as a gap,
        # because the columns the discriminator is read off are all probe columns.
        print(
            "  behavioural columns skipped (--no-probe): the discriminator needs them"
        )
        return
    print("  -- behaviour, 12 held-out layouts x 3 seeds, trained and sampled --")
    print("     rates, which are what a lengthened episode does not distort:")
    for key in RATES + DISCRIMINATOR:
        readings = "  ".join(f"{reading[key]:8.3f}" for reading in level["behaviour"])
        print(
            f"  {key:24s}{readings}   pooled "
            f"{level['behaviour pooled'][key]:8.3f}   random "
            f"{level['behaviour control'][key]:8.3f}"
        )
    print("     per-episode totals, kept beside the rates and not instead of them:")
    for key in TOTALS + ("victims", "n wedge"):
        readings = "  ".join(f"{reading[key]:8.3f}" for reading in level["behaviour"])
        print(
            f"  {key:24s}{readings}   pooled "
            f"{level['behaviour pooled'][key]:8.3f}   random "
            f"{level['behaviour control'][key]:8.3f}"
        )


def discriminator(levels: list[dict]) -> None:
    """Print the two columns named before the runs existed, and nothing else.

    **Supported** if, as the episode lengthens with the energy task held constant,
    ``killers per kill (cyc)`` rises materially above the 1.067 measured at the default
    *and* all three seeds agree in direction, *and* Predator-Predator separation falls
    below its own random control by more than the control's spread.

    **Not supported** if the within-cycle figure stays in the 1.00-1.08 band at every
    length, or if it rises only on the arm with the largest training-budget mismatch.

    No significance test: three seeds cannot carry one, and this project has retracted
    two conclusions to over-claimed statistics. Direction agreement plus the measured
    spread is the honest claim available. A single-seed maximum is not a bound and is
    not quoted as one.
    """
    print()
    print("=== the discriminator, written before the runs ===")
    print(
        f"{'arm':>10}{'killers/kill cyc':>18}{'per seed':>26}{'victims':>9}"
        f"{'2+ killers':>11}{'of victims':>11}{'1 kill moves':>13}{'raw':>8}"
        f"{'excess raw/cyc':>16}{'pred surv':>10}"
    )
    for level in levels:
        pooled = level["behaviour pooled"]
        per_seed = "  ".join(
            f"{reading['killers/kill (cyc)']:.3f}" for reading in level["behaviour"]
        )
        excess = pooled["killers/kill (cyc)"] - 1.0
        raw_excess = pooled["killers/kill (raw)"] - 1.0
        ratio = raw_excess / excess if excess > 0 else float("nan")
        victims = pooled["victims"]
        survivors = float(
            np.mean([reading["pred survivors"] for reading in level["trained"]])
        )
        print(
            f"{level['tag']:>10}{pooled['killers/kill (cyc)']:18.4f}{per_seed:>26}"
            f"{victims:9.0f}{pooled['multi-killer victims']:11.0f}"
            f"{pooled['share of victims 2+']:11.3f}{1.0 / max(victims, 1.0):13.4f}"
            f"{pooled['killers/kill (raw)']:8.3f}{ratio:16.2f}x{survivors:10.3f}"
        )
    print(
        "  '2+ killers' is the integer the mean is made of: victims that more than one "
        "Predator damaged inside one strike cycle. '1 kill moves' is how far one more "
        "such kill would shift the mean, which is 1/victims -- so an arm with few "
        "kills has a coarse denominator and its mean is jumpy rather than precise. "
        "'pred surv' is there because both pack columns move UP in a collapsing arm: "
        "see naive400, which reads the highest killers/kill in this experiment with "
        "0.000 of 4 Predators alive. A rise measured where the team is dying is not "
        "evidence of coordination."
    )
    print(
        "  'excess raw/cyc' divides the raw figure's excess over the floor of 1 by the "
        "within-cycle figure's. The raw column counts a Predator whose damage the "
        "victim healed off entirely and inflates with scattered lone wounding, which a "
        "longer "
        "episode gives more room for. It is not evidence and is printed to be "
        "discounted."
    )


def separation(levels: list[dict]) -> None:
    """Print the second half of the discriminator, with the control's own spread.

    Two nulls, and the weaker of them is the one usually quoted. The random-**action**
    control is a policy that barely leaves spawn, so it can read as clustered for
    reasons that have nothing to do with hunting together; the uniform **geometric**
    null -- the mean pairwise distance of that many uniform points in the arena -- is
    the one that cannot be gamed by an agent sitting still. Both are printed, and a fall
    below the action control alone is not read as convergence.
    """
    print()
    print("=== Predator-Predator separation, against a control re-measured per arm ===")
    print(
        f"{'arm':>10}{'trained per seed':>28}{'pooled':>9}{'random':>9}"
        f"{'ctrl spread':>12}{'gap':>8}{'beats spread':>14}{'uniform null':>14}"
    )
    for level in levels:
        draws, pooled_counts = control_by_draw(level)
        measured = pooled_counts["separation_sum"] / pooled_counts["separation_n"]
        # The per-draw decomposition must reproduce the pooled control the tables above
        # were built from, rather than being a second measurement of the same thing.
        assert abs(measured - level["behaviour control"]["pred-pred sep m"]) < 1e-9, (
            "the per-draw control does not partition the pooled control: "
            f"{measured} against {level['behaviour control']['pred-pred sep m']}"
        )
        spread = float(np.ptp(draws))
        trained = level["behaviour pooled"]["pred-pred sep m"]
        gap = trained - measured
        per_seed = "  ".join(
            f"{reading['pred-pred sep m']:7.2f}" for reading in level["behaviour"]
        )
        null = uniform_separation_reference(
            level["runs"][0], resolve_env_config(level["runs"][0]).num_predators
        )
        print(
            f"{level['tag']:>10}{per_seed:>28}{trained:9.2f}{measured:9.2f}"
            f"{spread:12.2f}{gap:+8.2f}{str(gap < -spread):>14}{null:14.2f}"
        )
    print(
        f"  'ctrl spread' is the full range over the {CONTROL_DRAWS} action draws of "
        "the random control on the same layouts. 'beats spread' requires the trained "
        "arm to sit below that control by more than the control's own range -- the "
        "order's "
        "clause, applied to the weaker of the two nulls. The uniform geometric null is "
        "the mean pairwise distance of that many uniform points in the arena."
    )


def main(argv: list[str] | None = None) -> int:
    """Print the premise, the budget, every arm per seed, then the discriminator."""
    parser = argparse.ArgumentParser(description="Report Milestone 4's time arms.")
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Arms to report, e.g. --tags t200 naive400. Omit for all five, which "
        "requires all five trained.",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Report only what is on disk, skipping the 12-layout behavioural probe.",
    )
    arguments = parser.parse_args(argv)
    # The reference arm is asserted to be configs/default.yaml rather than retrained,
    # which is what licenses using it as this experiment's 200 step level.
    check_reference_arm()
    arithmetic()

    wanted = arguments.tags or [TIME.tag(values) for values in TIME.levels]
    levels = []
    for values in TIME.levels:
        if TIME.tag(values) not in wanted:
            continue
        level = read_level(TIME, values, not arguments.no_probe)
        level["values"] = values
        level["tag"] = TIME.tag(values)
        level["on axis"] = TIME.on_axis(values)
        levels.append(level)
    print()
    print(f"arms read: {[level['tag'] for level in levels]}   seeds {list(SEEDS)}")
    for level in levels:
        print(f"  {level['tag']:>10}  {level['runs'][0].rsplit('/', 1)[0]}")
    budget(levels)
    for level in levels:
        per_arm(level)
    if arguments.no_probe:
        return 0
    discriminator(levels)
    separation(levels)

    axis = [level for level in levels if level["on axis"]]
    if len(axis) < 2:
        return 0
    print()
    print("=== direction across the axis, paired by seed, no significance test ===")
    # Adjacent steps, then the whole axis end to end. The ends are the comparison a
    # three-seed design can actually make -- adjacent levels of any dial in this
    # project sit inside the seed noise -- and the end-to-end pair is skipped when there
    # are only two arms, because it would be the same comparison printed twice.
    pairs = [("adjacent ", left, right) for left, right in zip(axis, axis[1:])]
    if len(axis) > 2:
        pairs.append(("end to end", axis[0], axis[-1]))
    # The discriminator columns, then the confound columns, then the two columns
    # Milestones 3c and 3d were decided on. Only the first group was named in advance,
    # and a direction verdict on ten correlated columns is a licence to quote whichever
    # one moved -- so the groups are labelled and the order of argument is fixed here
    # rather than chosen after reading.
    for key in DISCRIMINATOR + (
        "kills/200 steps",
        "pred stalled frac",
        "pred rest-branch frac",
        "pred speed m/s",
        "discipline",
        "hit rate",
    ):
        print(f"  {key}")
        for label, left, right in pairs:
            verdict = direction(
                [reading[key] for reading in left["behaviour"]],
                [reading[key] for reading in right["behaviour"]],
            )
            print(f"    {label} {left['tag']:>8} -> {right['tag']:<10}{verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
