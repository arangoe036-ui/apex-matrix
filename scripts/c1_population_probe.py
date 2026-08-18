"""What a C1 episode looks like as an ecosystem, measured in the arm's OWN arena.

Stage C asks for the Milestone 9.5 metric set at the longer horizon, and five of those
columns are in no ``summary.json``: the population **trajectory** rather than its
endpoint, deaths split by cause including a newborn that
never fed, the pregnancy fraction, and how far the average gestation got. Those
are properties of the steps inside an episode, and the trainer records only what an
episode ended with. This module replays the finished checkpoints and watches.

**Each arm is replayed in the arena it trained in** -- its own metabolism, its own
episode length, its own reproduction block -- which is the exact opposite of
``scripts/c2_biological_year``, and the difference is the whole point of running both.
C1 asks what this ecosystem does; C2 asks how much of a biological year it covers, on a
clock C1 deliberately rescaled. Replaying C1 under the shipped metabolism here would
answer neither question, and every number would still print.

**Episode length binds every count below.** A C1 episode is 400 steps against
Milestone 9's 200, so nothing here may be read against a Milestone 9 figure as a
per-episode total, and every accumulating
count is divided by the live agent-steps that produced it. The quartiles are the
exception and are not rates: they are a population read at a moment, and dividing a
head count by the steps that produced it would mean nothing.

Run: ``python -m scripts.c1_population_probe``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.c1_stage_c import ARMS, SEEDS
from src.algorithms.mappo import ACTION_DIM, EVAL_SEED_BAND, TEAMS
from src.envs.core_env import DRAG_LIMITED_SPEED, ApexMatrixEnv
from src.envs.observation import PREDATOR, PREY, SEX_FEMALE
from src.visualization.run_loader import (
    load_team_policies,
    resolve_carcass_config,
    resolve_env_config,
    resolve_identity_config,
    resolve_metabolism_config,
    resolve_reproduction_config,
    resolve_traits_config,
)

RUNS = Path("runs")
LAYOUTS = 30
TALLIES = Path("results/stage_c_ecosystem.json")


def build_own_env(run: str) -> ApexMatrixEnv:
    """Return the arena this run trained in, every block resolved from its own record.

    All six blocks, and the metabolism is the one that matters here: a C1 policy stepped
    through the shipped rates is being measured in a world it never saw, and its
    population trajectory would be a trajectory of the wrong ecosystem. This is the
    line found uncovered in ``viewer_behaviour_probe.build_env`` in Milestone 7, whose
    failure mode was a fake success, and
    ``test_the_population_probe_replays_each_arm_in_its_own_arena`` pins it here.
    """
    config = resolve_env_config(run)
    return ApexMatrixEnv(
        num_predators=config.num_predators,
        num_prey=config.num_prey,
        num_obstacles=config.num_obstacles,
        num_food=config.num_food,
        max_cycles=config.max_cycles,
        arena_size=config.arena_size,
        metabolism=resolve_metabolism_config(run),
        traits=resolve_traits_config(run),
        carcass=resolve_carcass_config(run),
        identity=resolve_identity_config(run),
        reproduction=resolve_reproduction_config(run),
    )


def probe(run: str, layouts: int, random_actions: bool) -> dict:
    """Replay ``layouts`` held-out episodes and return the ecosystem tallies.

    Returns:
        A dict of per-team population quantiles, death counts split by cause, the
        pregnancy exposure and its denominator, the gestation progress reached by every
        pregnancy, and the live agent-steps every rate here divides by.
    """
    device = torch.device("cpu")
    environment = build_own_env(run)
    policies = None if random_actions else load_team_policies(run, device=device)
    rng = np.random.default_rng(0)
    repro = environment.reproduction

    populations: dict[str, list[int]] = {team: [] for team in TEAMS}
    starts: dict[str, list[int]] = {team: [] for team in TEAMS}
    ends: dict[str, list[int]] = {team: [] for team in TEAMS}
    deaths = {team: {"starved": 0, "predated": 0} for team in TEAMS}
    newborn_never_fed = {team: 0 for team in TEAMS}
    newborn_deaths = {team: 0 for team in TEAMS}
    live_steps = {team: 0 for team in TEAMS}
    female_steps = pregnant_steps = 0
    gestations: list[float] = []
    counters = {
        "births": 0,
        "failed_births": 0,
        "matings": 0,
        "attempts": 0,
        "refused_pregnant": 0,
        "refused_energy": 0,
        "refused_cooldown": 0,
        "refused_taken": 0,
        "ready_without_partner": 0,
    }
    lengths: list[int] = []

    for index in range(layouts):
        # Seeded per episode for the same reason ``c2_biological_year.replay`` is: the
        # action is a Gaussian draw from the process-wide torch generator, so without
        # this every figure would depend on how many episodes ran before it.
        torch.manual_seed(EVAL_SEED_BAND + index)
        observations, _ = environment.reset(seed=EVAL_SEED_BAND + index)
        world = environment.world
        fed = np.zeros(world.alive.size, dtype=bool)
        reached = np.zeros(world.alive.size, dtype=np.int32)
        for team in TEAMS:
            starts[team].append(int(world.team_rows(team).size))
        steps = 0
        while environment.agents:
            alive_before = world.alive.copy()
            pregnant_before = world.pregnant.copy()
            for team in TEAMS:
                rows = world.team_rows(team)
                populations[team].append(int(rows.size))
                live_steps[team] += int(rows.size)
            females = np.flatnonzero(world.alive & (world.sex == SEX_FEMALE))
            female_steps += int(females.size)
            pregnant_steps += int(np.count_nonzero(world.pregnant[females]))

            actions: dict[str, np.ndarray] = {}
            if random_actions:
                for agent_id in environment.agents:
                    actions[agent_id] = rng.uniform(-1.0, 1.0, ACTION_DIM).astype(
                        np.float32
                    )
            else:
                for team in TEAMS:
                    live = [
                        agent_id
                        for agent_id in environment.agents
                        if agent_id.startswith(team)
                    ]
                    if not live:
                        continue
                    batch = torch.as_tensor(
                        np.stack([observations[agent_id] for agent_id in live]),
                        device=device,
                    )
                    drawn, _ = policies[team].act(batch)
                    for slot, agent_id in enumerate(live):
                        actions[agent_id] = drawn[slot].cpu().numpy()

            observations, _, _, _, infos = environment.step(actions)
            steps += 1
            # The furthest along any LIVE pregnancy got, and the liveness gate is not
            # optional. ``_advance_timers`` runs ``world.gestation += world.pregnant``
            # over the whole roster with no ``alive`` mask, and death clears neither
            # flag -- so a mother who dies while carrying goes on accumulating gestation
            # for the rest of the episode. Nothing in the arena reads that: births gate
            # on ``alive``, ``build_global_state`` zeroes columns 7:9 for a dead row,
            # and a corpse is asked for no observation. It reaches this probe only
            # because this probe is the first thing to read the raw array, and unmasked
            # it reports gestations "completed" at 215% of their own length.
            carrying = world.alive & world.pregnant
            reached[carrying] = np.maximum(reached[carrying], world.gestation[carrying])
            for agent_id, info in infos.items():
                row = world.agent_index[agent_id]
                if info["grazed"] or info["captures"]:
                    fed[row] = True
            # A pregnancy ends when it delivers OR when the mother dies, and both belong
            # in the denominator: counting only deliveries would report the completed
            # fraction of the pregnancies that completed.
            ended = np.flatnonzero(
                pregnant_before & alive_before & (~world.pregnant | ~world.alive)
            )
            for row in ended:
                gestations.append(float(reached[row]) / repro.gestation_steps)
                reached[row] = 0
            died = np.flatnonzero(alive_before & ~world.alive)
            for row in died:
                agent_id = world.agent_ids[int(row)]
                team = PREDATOR if world.is_predator[row] else PREY
                starved = bool(infos.get(agent_id, {}).get("starved", False))
                deaths[team]["starved" if starved else "predated"] += 1
                if not world.spawned[row]:
                    newborn_deaths[team] += 1
                    if not fed[row]:
                        newborn_never_fed[team] += 1
        lengths.append(steps)
        for team in TEAMS:
            ends[team].append(int(world.team_rows(team).size))
        # Pregnancies still running when the episode ended, so a mother who never
        # delivered is not silently dropped from the denominator.
        for row in np.flatnonzero(world.alive & world.pregnant):
            gestations.append(float(reached[row]) / repro.gestation_steps)
        tally = environment.reproduction_counters
        counters["births"] += tally.births
        counters["failed_births"] += tally.failed_births
        counters["matings"] += tally.matings
        counters["attempts"] += tally.attempts
        counters["refused_pregnant"] += tally.refused_pregnant
        counters["refused_energy"] += tally.refused_energy
        counters["refused_cooldown"] += tally.refused_cooldown
        counters["refused_taken"] += tally.refused_taken
        counters["ready_without_partner"] += tally.ready_without_partner
    environment.close()

    return {
        "episodes": layouts,
        "episode_length_mean": float(np.mean(lengths)),
        "live_agent_steps": live_steps,
        "population": {
            team: {
                "start": float(np.mean(starts[team])),
                "q1": float(np.percentile(populations[team], 25)),
                "median": float(np.percentile(populations[team], 50)),
                "q3": float(np.percentile(populations[team], 75)),
                "end": float(np.mean(ends[team])),
            }
            for team in TEAMS
        },
        "deaths": deaths,
        "newborn_deaths": newborn_deaths,
        "newborn_never_fed": newborn_never_fed,
        "female_live_steps": female_steps,
        "pregnant_steps": pregnant_steps,
        "pregnancies": len(gestations),
        "gestation_completed_mean": (
            float(np.mean(gestations)) if gestations else float("nan")
        ),
        "counters": counters,
        # Not measured here and not needed to be: the speed penalty is a locomotion
        # property and C1 moved no locomotion constant. THRUST_ACCEL, LINEAR_DRAG and
        # pregnant_speed_scale are all identical to the Milestone 9 arms, so the
        # measured 16.00 -> 11.20 m/s sprinting stands unchanged. Recorded as a derived
        # figure with its inputs, rather than re-measured and presented as new evidence.
        "sprint_speed_ms": DRAG_LIMITED_SPEED,
        "pregnant_sprint_speed_ms": DRAG_LIMITED_SPEED * repro.pregnant_speed_scale,
    }


HEADER = (
    f"{'arm':10s} {'seed':4s} {'pol':5s} {'team':9s} {'start':>6s} {'q1':>6s} "
    f"{'med':>6s} {'q3':>6s} {'end':>6s} {'starv/1k':>9s} {'pred/1k':>8s} "
    f"{'nb_dead':>8s} {'nb_unfed':>9s} {'preg%':>7s} {'gest%':>7s} {'steps':>8s}"
)


def pregnant_share(tally: dict) -> float:
    """Return the share of live FEMALE agent-steps spent pregnant.

    The denominator is female steps rather than all steps, because a male cannot be
    pregnant and including him would report the sex ratio as well as the exposure.
    """
    steps = tally["female_live_steps"]
    return tally["pregnant_steps"] / steps if steps else float("nan")


def format_rows(arm: str, seed: int, tag: str, tally: dict) -> list[str]:
    """Return one line per team, at delivered widths."""
    lines = []
    for team in TEAMS:
        steps = tally["live_agent_steps"][team]
        population = tally["population"][team]
        rate = 1000.0 / steps if steps else float("nan")
        lines.append(
            f"{arm:10s} {seed:<4d} {tag:5s} {team:9s} "
            f"{population['start']:6.2f} {population['q1']:6.2f} "
            f"{population['median']:6.2f} {population['q3']:6.2f} "
            f"{population['end']:6.2f} "
            f"{tally['deaths'][team]['starved'] * rate:9.3f} "
            f"{tally['deaths'][team]['predated'] * rate:8.3f} "
            f"{tally['newborn_deaths'][team]:8d} "
            f"{tally['newborn_never_fed'][team]:9d} "
            f"{100.0 * pregnant_share(tally):7.2f}"
            f" {100.0 * tally['gestation_completed_mean']:7.2f} "
            f"{steps:8d}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Probe every C1 arm and write the ecosystem tallies under ``results/``."""
    parser = argparse.ArgumentParser(
        description="Stage C: the C1 ecosystem, in detail."
    )
    parser.add_argument("--layouts", type=int, default=LAYOUTS)
    parser.add_argument("--out", default=str(TALLIES))
    arguments = parser.parse_args(argv)

    print(
        "Each arm replayed in ITS OWN arena: own metabolism, own 400 step episode, own "
        "reproduction block. Not comparable to any Milestone 9 figure -- two fields "
        "differ -- and every accumulating count is a rate per 1,000 live agent-steps."
    )
    print()
    print(HEADER)
    print("-" * len(HEADER))
    payload: dict[str, dict] = {}
    for arm in ARMS:
        for seed in SEEDS:
            run = str(RUNS / arm / f"seed{seed}")
            for tag, random_actions in (("train", False), ("rand", True)):
                tally = probe(run, arguments.layouts, random_actions)
                payload[f"{arm}/seed{seed}/{tag}"] = tally
                for line in format_rows(arm, seed, tag, tally):
                    print(line)
    print()
    for arm in ARMS:
        seeds = [payload[f"{arm}/seed{seed}/train"] for seed in SEEDS]
        attempts = [tally["counters"]["attempts"] for tally in seeds]
        matings = [tally["counters"]["matings"] for tally in seeds]
        births = [tally["counters"]["births"] for tally in seeds]
        failed = [tally["counters"]["failed_births"] for tally in seeds]
        print(
            f"{arm:10s} attempts {attempts}  matings {matings}  births {births}  "
            f"failed {failed}"
        )
        for cause in (
            "refused_pregnant",
            "refused_energy",
            "refused_cooldown",
            "refused_taken",
            "ready_without_partner",
        ):
            values = [tally["counters"][cause] for tally in seeds]
            print(f"{'':10s}   {cause:24s} {values}")
    Path(arguments.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\ntallies: {arguments.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
