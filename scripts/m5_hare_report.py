"""Milestone 5: does coordination appear once acting ALONE stops working?

Four coordination traits have been built -- a proximity reward, damage sharing, visible
wounds, a priced swing -- and none produced packing. The traits ledger says why: a lone
Predator can catch a Prey in open ground, so
every one of them was added on top of a solved solo problem. This milestone removes that
by giving the Prey the hare's two defences, staged as separate arms: legs, then
stillness.

**Read the two premises first, because both of the ones this experiment was handed were
wrong.** :func:`premise` recomputes them in the arena rather than quoting them:

1. *"``MAX_SPEED`` is the only speed constant."* It is not. ``THRUST_ACCEL`` against
   ``LINEAR_DRAG`` fixes a terminal speed of 16.0 m/s, which sits above the 12.0 cruise
   ceiling and **below** the 19.2 sprint one -- so the sprint ceiling has never bound
   anything and a sprinting agent is limited by drag.
2. *"Prey at 1.25x is a sensible asymmetry."* The ratio is; the placement was not. At
   12.0 against 15.0 both sprint ceilings are unreachable, both teams still top out at
   16.0, and the asymmetry in a full-effort chase is **exactly zero**. The cruise
   ceiling barely binds either: 0.14% of Predator and 0.28% of live Prey agent-steps
   reach it at all, and the median agent runs at 24-28% of it -- re-measured per arm by
   :func:`sensory_pass`. So the arms keep the 1.25x ratio and move the
   pair down to 8.0/10.0, where both ceilings are inside the drag limit and the ratio is
   real in both regimes.

**The headline metric changes, and that matters more here than anywhere so far.** If
solo hunting stops working the kill *rate* falls -- that is the treatment working, not
failing -- so kills per episode is the wrong discriminator and would read as a
regression. Coordination is supported only if the **share of kills that are joint**
rises against this arm's own uniform-random control, with all three seeds agreeing in
direction. And a share computed over a handful of victims is noise, so
:func:`discriminator` prints the victim count beside every ratio and refuses to call an
arm anything but degenerate below :data:`MIN_VICTIMS` pooled.

**The behavioural half of this report can no longer run, and that is Milestone 6.1's
accepted price rather than a defect here.** M6.1 widened the observation from 120 floats
to 136 -- a neighbour slot now carries its relative motion -- so every checkpoint under
``runs/m5_hare_*`` and ``runs/m3d_cost_c000`` is refused by name by
``run_loader._check_widths`` and no probe can be run against these four arms again. What
survives: :func:`premise`, :func:`per_arm` and every ecosystem column, which come from
each run's own ``summary.json`` and are still readable with ``--no-probe``. Every
behavioural figure this report ever produced, plus Milestone 6's encirclement measure
computed on the same four arms before the width changed, is frozen in
``scripts/m6_frozen_m5.py`` and reported by ``scripts/m6_intent_report``. That module
exists precisely because this one stopped working.

Run: ``python -m scripts.m5_hare_report --no-probe`` for every arm on disk, or
``python -m scripts.m5_hare_report --no-probe --tags ref hide`` for a subset.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from scripts.m3d_cost_sweep import (
    HARE_PREDATOR_SPEED,
    HARE_PREY_RATIO,
    HARE_PREY_SPEED,
    PARAMETERS,
    SEEDS,
    check_reference_arm,
)
from scripts.m4_time_report import control_by_draw
from scripts.tuning_report import HEADLINE, direction, read_level
from scripts.viewer_behaviour_probe import EVAL_SEEDS, build_env
from src.envs import observation as obs
from src.envs.core_env import DRAG_LIMITED_SPEED, MOVING_SPEED_EPS, ApexMatrixEnv
from src.envs.observation import MAX_SPEED, SPRINT_MULTIPLIER, TraitConfig
from src.visualization.run_loader import load_team_policies, resolve_traits_config

HARE = PARAMETERS["hare"]
# Pooled victims below which a joint-kill share is a ratio of small integers and is not
# reported as anything. 20 is the threshold chosen in advance; at 20 victims one more
# co-attacked kill moves the mean by 0.05, which is the size of every effect this
# project has ever measured on this column.
MIN_VICTIMS = 20
# The discriminator, written before the arms were trained, and the only columns a
# verdict may be read off.
DISCRIMINATOR = (
    "killers/kill (cyc)",
    "share of victims 2+",
    "multi-killer victims",
    "killers/kill (raw)",
)
# What the treatment is expected to change, and what it must not be read as evidence on.
RATES = (
    "kills/200 steps",
    "attempts/1k pred-steps",
    "strikes/1k pred-steps",
    "hit rate",
    "discipline",
    "grazes/1k prey-steps",
    "pred speed m/s",
    "prey speed m/s",
    "pred stalled frac",
    "pred rest-branch frac",
    "prey frozen frac",
    "prey concealed frac",
    "pred-pred sep m",
)
TOTALS = ("attempts/ep", "strikes landed/ep", "wounds/ep", "strikes per victim")
FULL_THRUST = np.array([1.0, 0.0, 1.0, -1.0], dtype=np.float32)
CRUISE = np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)


def achievable_top_speed(traits: TraitConfig, action: np.ndarray) -> dict[str, float]:
    """Return the speed each team settles at holding ``action``, measured in the arena.

    Not computed from the ceilings, because the ceilings are exactly what is in
    question. One agent per team in a wide empty arena, physiology held full -- stamina,
    energy and health each scale thrust, and an agent left to run with nothing to eat
    settles at 7.80 m/s, which would be a measurement of starvation.
    """
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=4096,
        arena_size=400.0,
        traits=traits,
    )
    environment.reset(seed=0)
    world = environment.world
    world.agents["predator_0"].position[:] = (40.0, 40.0)
    world.agents["prey_0"].position[:] = (40.0, 360.0)
    for agent_id in ("predator_0", "prey_0"):
        world.agents[agent_id].velocity[:] = 0.0
        world.agents[agent_id].orientation = 0.0
    for _ in range(200):
        environment.step({"predator_0": action, "prey_0": action})
        world.stamina[:] = obs.MAX_STAMINA
        world.energy[:] = obs.MAX_ENERGY
        world.health[:] = obs.MAX_HEALTH
    environment.close()
    return {
        "predator": float(np.hypot(*world.agents["predator_0"].velocity)),
        "prey": float(np.hypot(*world.agents["prey_0"].velocity)),
    }


def premise() -> None:
    """Print both premises this milestone was built on, recomputed not quoted."""
    print("=== the premises, and both of them were wrong ===")
    print(
        "  1. MAX_SPEED is NOT the only speed constant. THRUST_ACCEL against "
        "LINEAR_DRAG fixes a terminal speed of "
        f"{DRAG_LIMITED_SPEED:.3f} m/s, which sits ABOVE the {MAX_SPEED:.1f} cruise "
        f"ceiling and BELOW the {SPRINT_MULTIPLIER * MAX_SPEED:.1f} sprint one. So the "
        "sprint ceiling has never bound anything, and a ceiling raised past the drag "
        "limit buys no speed at all."
    )
    print(
        "  2. The 1.25x RATIO is kept exactly; its PLACEMENT is the correction. Below, "
        "'ordered' is the order's literal pair and 'arm' is what the arms run."
    )
    print()
    print(
        f"{'pair':>10}{'ceilings p/y':>16}{'sprint ceilings':>17}"
        f"{'cruise top p/y':>17}{'sprint top p/y':>17}{'sprint ratio':>13}"
    )
    pairs = (
        ("reference", TraitConfig()),
        ("ordered", TraitConfig(prey_max_speed=MAX_SPEED * HARE_PREY_RATIO)),
        (
            "arm",
            TraitConfig(
                predator_max_speed=HARE_PREDATOR_SPEED, prey_max_speed=HARE_PREY_SPEED
            ),
        ),
    )
    reference_sprint = 0.0
    arm_sprint = 0.0
    for label, traits in pairs:
        cruise = achievable_top_speed(traits, CRUISE)
        sprint = achievable_top_speed(traits, FULL_THRUST)
        if label == "reference":
            reference_sprint = sprint["predator"]
        if label == "arm":
            arm_sprint = sprint["predator"]
        ceilings = f"{traits.predator_max_speed:.1f}/{traits.prey_max_speed:.1f}"
        sprint_ceilings = (
            f"{SPRINT_MULTIPLIER * traits.predator_max_speed:.1f}/"
            f"{SPRINT_MULTIPLIER * traits.prey_max_speed:.1f}"
        )
        cruise_top = f"{cruise['predator']:.2f}/{cruise['prey']:.2f}"
        sprint_top = f"{sprint['predator']:.2f}/{sprint['prey']:.2f}"
        print(
            f"{label:>10}{ceilings:>16}{sprint_ceilings:>17}{cruise_top:>17}"
            f"{sprint_top:>17}{sprint['prey'] / sprint['predator']:13.3f}"
        )
    print(
        "  Read the 'ordered' row: both teams top out at the same speed, so the "
        "asymmetry a full-effort chase would feel is exactly 1.000. That is the arm "
        "the order specified, and it would have measured nothing. The 'arm' row "
        f"realizes {HARE_PREY_RATIO} in both regimes."
    )
    print(
        "  The cost, stated: the Prey team's achievable top speed is UNCHANGED from "
        "the reference, and the whole asymmetry is the Predator team losing "
        f"{reference_sprint:.2f} -> {arm_sprint:.2f} m/s. Only one team's locomotion "
        "moved, which is the cleanest attribution available -- and the uniform-random "
        "control re-measured at every arm is what separates 'Predators are slower' "
        "from 'Predators coordinate'."
    )


def sensory_pass(level: dict) -> dict[str, float]:
    """Step one arm's own policies through the held-out layouts and read its sensors.

    Two measurements off one rollout, because both are about what the observation
    actually contains rather than about what the arena did:

    * **Saturation.** The per-team maximum of ``|velocity channel|`` and the count of
      channels that reached the ``[-1, 1]`` clip. Normalizing by a per-team ceiling is
      the fix for a velocity channel that was found saturated -- so the fix is measured
      rather than asserted. The normalizer is each row's own sprint ceiling, which is
      the exact supremum of the speed it can reach, so the count should be zero and the
      maximum
      strictly under 1.0.
    * **Whether the speed ceiling binds at all.** The share of live agent-steps at or
      above the team's own cruise ceiling, and the median speed as a fraction of it.
      This is the reading that decided the milestone's levels, and it is measured here
      rather than quoted: a ceiling nothing reaches is not a treatment.
    * **What hiding removed.** The same observations rebuilt with ``prey_freeze_hiding``
      switched off and nothing else touched, counting the Predator beams whose resolved
      entity type changed. This is the only reading that answers "did the treatment
      fire at all", and it is the reading the M3b proximity reward never had.
    """
    worst = {"predator": 0.0, "prey": 0.0}
    speeds: dict[str, list[float]] = {"predator": [], "prey": []}
    clipped = 0
    steps = 0
    predator_steps = 0
    removed = 0
    steps_with_removal = 0
    rays = slice(obs.SELF_STATE_DIM, obs.SELF_STATE_DIM + obs.RAYCAST_DIM)
    types = slice(obs.NUM_BEAMS, obs.RAYCAST_DIM)
    for run in level["runs"]:
        traits = resolve_traits_config(run)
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
                observations, _, _, _, _ = environment.step(actions)
                steps += 1
                for agent_id, vector in observations.items():
                    team = "predator" if agent_id.startswith("predator") else "prey"
                    reading = float(np.abs(vector[:2]).max())
                    worst[team] = max(worst[team], reading)
                    clipped += int(reading >= 1.0)
                world = environment.world
                for team, mask in (
                    ("predator", world.is_predator),
                    ("prey", ~world.is_predator),
                ):
                    rows = np.flatnonzero(mask & world.alive)
                    speeds[team].extend(
                        np.hypot(
                            world.velocities[rows, 0], world.velocities[rows, 1]
                        ).tolist()
                    )
                predators = [a for a in observations if a.startswith("predator")]
                predator_steps += len(predators)
                if not traits.prey_freeze_hiding or not predators:
                    continue
                world.traits = TraitConfig(
                    predator_max_speed=traits.predator_max_speed,
                    prey_max_speed=traits.prey_max_speed,
                )
                try:
                    unhidden = obs.build_observations(world, predators)
                finally:
                    world.traits = traits
                # Beams, not one-hot entries: a beam that stops resolving a Prey and
                # starts resolving what is behind it moves two entries, and counting
                # entries would report the same event twice.
                shape = (obs.NUM_BEAMS, obs.NUM_ENTITY_TYPES)
                changed = sum(
                    int(
                        np.any(
                            unhidden[agent_id][rays][types].reshape(shape)
                            != observations[agent_id][rays][types].reshape(shape),
                            axis=1,
                        ).sum()
                    )
                    for agent_id in predators
                )
                removed += changed
                steps_with_removal += int(changed > 0)
        environment.close()
    ceilings = {"predator": traits.predator_max_speed, "prey": traits.prey_max_speed}
    at_ceiling = {
        team: float(np.mean(np.asarray(values) >= ceilings[team] - 1e-6))
        for team, values in speeds.items()
    }
    median_share = {
        team: float(np.median(values)) / ceilings[team]
        for team, values in speeds.items()
    }
    return {
        "pred max |v channel|": worst["predator"],
        "prey max |v channel|": worst["prey"],
        "channels at the clip": float(clipped),
        "pred steps at the ceiling": at_ceiling["predator"],
        "prey steps at the ceiling": at_ceiling["prey"],
        "pred median / ceiling": median_share["predator"],
        "prey median / ceiling": median_share["prey"],
        "beams removed": float(removed),
        "beams removed/1k pred-steps": 1000.0 * removed / max(predator_steps, 1),
        "steps with a removal": float(steps_with_removal),
        "share of steps with a removal": steps_with_removal / max(steps, 1),
    }


def per_arm(level: dict) -> None:
    """Print one arm per seed: the ecosystem, then behaviour as rates and as totals.

    Per seed always. The pooling convention is the tuning map's and is stated once:
    ecosystem columns are per-episode means over the 30 held-out layouts each seed runs,
    and all three seeds run the identical 30, so mean-of-seeds and pooled are the same
    arithmetic. Behavioural ratios are pooled into one numerator and one denominator,
    because the seeds contribute wildly unequal samples -- and on these arms that is
    worse than usual, since an arm where solo hunting fails supplies far fewer victims.
    The pooled row is therefore **not** the mean of the per-seed values beside it.
    """
    predator, prey, hiding = level["values"]
    print()
    print(
        f"=== {level['tag']}: ceilings {predator:.1f}/{prey:.1f} "
        f"(prey/pred {prey / predator:.2f}x), hiding {'ON' if hiding else 'off'}, "
        f"{'ON AXIS' if level['on axis'] else 'CONTROL'} ==="
    )
    for key in HEADLINE + ("episode length",):
        values = [reading[key] for reading in level["trained"]]
        control = [reading[key] for reading in level["control"]]
        readings = "  ".join(f"{value:8.3f}" for value in values)
        print(
            f"  {key:18s}{readings}   mean {float(np.mean(values)):8.3f}  range "
            f"{float(np.ptp(values)):6.3f}   random {float(np.mean(control)):8.3f}"
        )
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
    if "behaviour" not in level:
        print(
            "  behavioural columns skipped (--no-probe): the discriminator needs them"
        )
        return
    print("  -- behaviour, 12 held-out layouts x 3 seeds, trained and sampled --")
    for key in RATES + DISCRIMINATOR:
        readings = "  ".join(f"{reading[key]:8.3f}" for reading in level["behaviour"])
        print(
            f"  {key:26s}{readings}   pooled "
            f"{level['behaviour pooled'][key]:8.3f}   random "
            f"{level['behaviour control'][key]:8.3f}"
        )
    print("     per-episode totals, kept beside the rates and not instead of them:")
    for key in TOTALS + ("victims",):
        readings = "  ".join(f"{reading[key]:8.3f}" for reading in level["behaviour"])
        print(
            f"  {key:26s}{readings}   pooled "
            f"{level['behaviour pooled'][key]:8.3f}   random "
            f"{level['behaviour control'][key]:8.3f}"
        )
    print("  -- the sensors, which is where a per-team ceiling can go wrong --")
    for key, value in level["sensors"].items():
        print(f"  {key:32s}{value:12.4f}")


def chase(levels: list[dict]) -> None:
    """Print the realized speed of each team, which is the premise nobody measured.

    **The claim this milestone was built on does not survive being measured.** The
    traits ledger states that trained Predators cruise at
    4.66 m/s against Prey at 1.69 m/s, and concludes there is no chase asymmetry to
    exploit. Those two figures are a **trained** Predator team against a
    **uniform-random** Prey team.
    Against a trained Prey team on the same held-out layouts, the Predators are the
    slower animal, in every seed and in both action conventions:

    * sampled -- the convention every figure in this project is measured in -- 3.50 m/s
      Predator against 3.90 m/s Prey on the reference arm, and Prey are ahead on all
      three seeds.
    * deterministic, 3.81 against 4.99, again on all three seeds.

    So the chase asymmetry was not absent before this milestone; it existed already and
    pointed at the Prey. What is absent is a Predator team that needs help. The column
    below is the same reading per arm, so the treatment's effect on realized speed can
    be told from its effect on the ceiling.
    """
    print()
    print("=== the realized chase, and it was never symmetric ===")
    print(
        f"{'arm':>10}{'pred m/s':>10}{'prey m/s':>10}{'prey/pred':>11}"
        f"{'ceiling ratio':>15}{'pred per seed':>26}{'prey per seed':>26}"
    )
    for level in levels:
        pooled = level["behaviour pooled"]
        predator, prey, _ = level["values"]
        per_seed = {
            key: "  ".join(f"{reading[key]:7.3f}" for reading in level["behaviour"])
            for key in ("pred speed m/s", "prey speed m/s")
        }
        print(
            f"{level['tag']:>10}{pooled['pred speed m/s']:10.3f}"
            f"{pooled['prey speed m/s']:10.3f}"
            f"{pooled['prey speed m/s'] / pooled['pred speed m/s']:11.3f}"
            f"{prey / predator:15.3f}{per_seed['pred speed m/s']:>26}"
            f"{per_seed['prey speed m/s']:>26}"
        )
    print(
        "  'ceiling ratio' is what the traits say; 'prey/pred' is what the arena "
        "delivered. The reference arm already ran a 1.1x asymmetry in the Prey's "
        "favour at a SHARED ceiling, which is the premise correction: the ledger's "
        "4.66 against 1.69 compared a trained Predator team with a uniform-random "
        "Prey team, and the conclusion that solo hunting is easy because Predators "
        "are faster does not follow from it."
    )


def discriminator(levels: list[dict]) -> None:
    """Print the joint-kill share, the victim count, and the degeneracy verdict.

    **Supported** if ``killers per kill (cyc)`` and ``share of victims 2+`` rise above
    this arm's own uniform-random control with all three seeds agreeing in direction.
    **Not supported** if they stay at or below it, however far the kill rate has fallen:
    a collapse in kills with an unchanged joint share means solo hunting got harder and
    nothing replaced it.

    **Degenerate** if the arm yields fewer than :data:`MIN_VICTIMS` victims pooled. That
    is not a third outcome to be argued around -- it is the statement that the ratio has
    no denominator worth dividing by, and the column prints the verdict rather than
    leaving a reader to notice. One more co-attacked kill moves the mean by 1/victims,
    which is printed beside it.

    The raw count is printed to be discounted, never quoted: it credits a Predator whose
    damage the victim healed off entirely, and it inflated by 3.0x the last time the two
    were compared.
    """
    print()
    print("=== the discriminator, written before the arms were trained ===")
    print(
        f"{'arm':>10}{'killers/kill cyc':>18}{'per seed':>26}{'ctrl':>7}"
        f"{'victims':>9}{'2+ killers':>11}{'share 2+':>10}{'ctrl':>7}"
        f"{'1 kill moves':>13}{'raw':>7}{'verdict':>13}"
    )
    for level in levels:
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        victims = pooled["victims"]
        per_seed = "  ".join(
            f"{reading['killers/kill (cyc)']:.3f}" for reading in level["behaviour"]
        )
        verdict = "DEGENERATE" if victims < MIN_VICTIMS else ""
        print(
            f"{level['tag']:>10}{pooled['killers/kill (cyc)']:18.4f}{per_seed:>26}"
            f"{control['killers/kill (cyc)']:7.3f}{victims:9.0f}"
            f"{pooled['multi-killer victims']:11.0f}"
            f"{pooled['share of victims 2+']:10.3f}"
            f"{control['share of victims 2+']:7.3f}"
            f"{1.0 / max(victims, 1.0):13.4f}{pooled['killers/kill (raw)']:7.3f}"
            f"{verdict:>13}"
        )
    print(
        f"  'verdict' is DEGENERATE below {MIN_VICTIMS} pooled victims, which is the "
        "order's own gate: the share is then a ratio of small integers and its "
        "movement is noise. '1 kill moves' is 1/victims, i.e. how far one more "
        "co-attacked kill would shift the mean."
    )
    print(
        "  'ctrl' is the uniform-random control on the SAME held-out layouts, "
        "re-measured at every arm rather than carried across -- a random Predator "
        "team at a lower speed ceiling has its own chance floor for co-attack, and "
        "crediting that to the treatment is the error this column exists to prevent."
    )
    survivors = {
        level["tag"]: float(
            np.mean([reading["pred survivors"] for reading in level["trained"]])
        )
        for level in levels
    }
    print(
        "  Predator survivors per arm: "
        + ", ".join(f"{tag} {value:.3f}/4" for tag, value in survivors.items())
        + ". Both pack columns move UP in a collapsing arm -- Milestone 4's naive400 "
        "read the highest killers/kill in that experiment with 0.000 of 4 alive -- "
        "so a rise measured where the team is dying is not evidence of coordination."
    )


def hiding(levels: list[dict]) -> None:
    """Print whether the hiding trait fired, and whether its trade-off is real.

    Two questions, and the second was flagged in advance as a possible degeneracy.
    Freezing means not grazing and food does not come to a stationary animal, and a
    frozen Prey is also on the metabolic resting branch -- ``MOVING_SPEED_EPS`` is the
    same threshold for both -- so hiding is doubly attractive and a Prey team could
    rationally freeze until it starved. If it does, the arm is degenerate and that is a
    finding rather than something to tune away from.
    """
    print()
    print("=== hiding: did the trait fire, and what did stillness cost ===")
    print(
        f"{'arm':>10}{'hiding':>8}{'prey frozen':>13}{'ctrl':>8}{'concealed':>11}"
        f"{'ctrl':>8}{'beams/1k p-steps':>18}{'steps w/ removal':>18}"
    )
    for level in levels:
        pooled = level["behaviour pooled"]
        control = level["behaviour control"]
        sensors = level["sensors"]
        print(
            f"{level['tag']:>10}{('ON' if level['values'][2] else 'off'):>8}"
            f"{pooled['prey frozen frac']:13.4f}{control['prey frozen frac']:8.4f}"
            f"{pooled['prey concealed frac']:11.4f}"
            f"{control['prey concealed frac']:8.4f}"
            f"{sensors['beams removed/1k pred-steps']:18.3f}"
            f"{sensors['share of steps with a removal']:18.4f}"
        )
    print(
        "  'prey frozen' and 'concealed' are recorded on every arm, hiding on or "
        "off, so the arms with the trait off are the counterfactual: they say how "
        "often hiding WOULD have fired. 'concealed' is the subset of frozen where "
        "the nearest Predator is beyond the flush distance, i.e. where it acts."
    )
    print(
        "  'beams/1k p-steps' is measured by rebuilding each Predator's observation "
        "with the trait switched off and nothing else touched, then counting the "
        "beams whose resolved entity type changed. Zero on the arms with hiding off "
        "by construction. It is the only column that answers 'did the treatment "
        "fire at all', which is the question the M3b proximity reward never got."
    )
    print()
    print("  the trade-off, and whether Prey simply froze until they starved:")
    print(
        f"{'arm':>10}{'prey starved/ep':>17}{'ctrl':>8}{'prey eaten/ep':>15}"
        f"{'grazes/1k prey-steps':>22}{'ctrl':>8}{'prey survivors':>16}"
    )
    for level in levels:
        starved = [reading["prey starved/ep"] for reading in level["trained"]]
        eaten = [reading["prey eaten/ep"] for reading in level["trained"]]
        survivors = [reading["prey survivors"] for reading in level["trained"]]
        control_starved = [reading["prey starved/ep"] for reading in level["control"]]
        print(
            f"{level['tag']:>10}{float(np.mean(starved)):17.3f}"
            f"{float(np.mean(control_starved)):8.3f}{float(np.mean(eaten)):15.3f}"
            f"{level['behaviour pooled']['grazes/1k prey-steps']:22.3f}"
            f"{level['behaviour control']['grazes/1k prey-steps']:8.3f}"
            f"{float(np.mean(survivors)):16.3f}"
        )
    print(
        "  Prey surviving more IS the mechanism rather than a confound, and is "
        "reported as mortality per unit time above so it cannot be mistaken for an "
        "accident. What would make an arm degenerate is the other column: "
        "starvations rising while grazing falls -- a team that hid instead of eating."
    )


def separation(levels: list[dict]) -> None:
    """Print Predator-Predator separation against a control re-measured per arm.

    The control has to be re-measured here for a reason specific to this experiment: a
    uniform-random Predator team at a lower speed ceiling diffuses less far in the same
    number of steps, so carrying the reference arm's control across would credit the
    ceiling's own effect on random motion to the treatment.
    """
    print()
    print("=== Predator-Predator separation, control re-measured per arm ===")
    print(
        f"{'arm':>10}{'trained per seed':>28}{'pooled':>9}{'random':>9}"
        f"{'ctrl spread':>12}{'gap':>8}{'beats spread':>14}"
    )
    for level in levels:
        draws, pooled_counts = control_by_draw(level)
        measured = pooled_counts["separation_sum"] / pooled_counts["separation_n"]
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
        print(
            f"{level['tag']:>10}{per_seed:>28}{trained:9.2f}{measured:9.2f}"
            f"{spread:12.2f}{gap:+8.2f}{str(gap < -spread):>14}"
        )


def directions(levels: list[dict]) -> None:
    """Print every one-trait comparison, paired by seed, with no significance test.

    Three seeds cannot carry a significance test and this project has retracted two
    conclusions to over-claimed statistics, so what is printed is direction agreement
    plus the measured spread. The pairs are fixed here rather than chosen after reading,
    and each one moves exactly one trait: ``ref -> fast`` is the speed pair, while
    ``ref -> hide`` and ``fast -> fasthide`` are the hiding boolean. ``fasthide``
    against ``hide`` is not printed: it moves the speed pair, and a verdict on it would
    read one trait as another.
    """
    by_tag = {level["tag"]: level for level in levels}
    pairs = [
        ("speed alone  ", "ref", "fast"),
        ("hiding alone ", "ref", "hide"),
        ("hiding on top", "fast", "fasthide"),
        ("both traits  ", "ref", "fasthide"),
    ]
    available = [
        (label, by_tag[left], by_tag[right])
        for label, left, right in pairs
        if left in by_tag and right in by_tag
    ]
    if not available:
        return
    print()
    print("=== direction, paired by seed, one trait per comparison, no p-values ===")
    for key in DISCRIMINATOR + (
        "kills/200 steps",
        "prey frozen frac",
        "pred speed m/s",
        "discipline",
        "hit rate",
    ):
        print(f"  {key}")
        for label, left, right in available:
            verdict = direction(
                [reading[key] for reading in left["behaviour"]],
                [reading[key] for reading in right["behaviour"]],
            )
            print(f"    {label} {left['tag']:>8} -> {right['tag']:<10}{verdict}")


def main(argv: list[str] | None = None) -> int:
    """Print the premises, every arm per seed, then the discriminator."""
    parser = argparse.ArgumentParser(description="Report Milestone 5's hare arms.")
    parser.add_argument(
        "--tags",
        nargs="+",
        help="Arms to report, e.g. --tags ref hide. Omit for all four, which requires "
        "all four trained.",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Report only what is on disk, skipping the behavioural probe.",
    )
    arguments = parser.parse_args(argv)
    # The reference arm is asserted to be configs/default.yaml trained before traits
    # existed, not retrained, which is what licenses using it as this experiment's
    # shared-ceiling level.
    check_reference_arm()
    premise()

    wanted = arguments.tags or [HARE.tag(values) for values in HARE.levels]
    levels = []
    for values in HARE.levels:
        if HARE.tag(values) not in wanted:
            continue
        level = read_level(HARE, values, not arguments.no_probe)
        level["values"] = values
        level["tag"] = HARE.tag(values)
        level["on axis"] = HARE.on_axis(values)
        if not arguments.no_probe:
            level["sensors"] = sensory_pass(level)
        levels.append(level)
    print()
    print(f"arms read: {[level['tag'] for level in levels]}   seeds {list(SEEDS)}")
    for level in levels:
        print(f"  {level['tag']:>10}  {level['runs'][0].rsplit('/', 1)[0]}")
    print(
        f"  MOVING_SPEED_EPS {MOVING_SPEED_EPS} m/s is both the metabolic resting "
        "threshold and the freeze-to-hide predicate, so hiding and resting are one "
        "decision and the trade-off cannot be had for free."
    )
    for level in levels:
        per_arm(level)
    if arguments.no_probe:
        return 0
    chase(levels)
    discriminator(levels)
    hiding(levels)
    separation(levels)
    directions(levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
