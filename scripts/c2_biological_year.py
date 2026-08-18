"""Stage C, question 2: does the population survive **one biological year**?

**No training.** Twelve existing checkpoints are replayed under the **shipped**
metabolism with ``max_cycles`` set to one biological year on the wolf anchor, and the
episode ends when the last agent dies.

**Why this is nearly free.** ``ApexMatrixEnv.step`` rebuilds ``self.agents`` each step
excluding everything terminated or truncated, so ``while env.agents:`` exits at
extinction. Setting a large cap and measuring where the episode stops IS the quantity:
nothing has to detect extinction, because extinction is what ends the loop.

**The conversion, and it is scale-free.** ``t_starve`` is the time from full energy to
death for an agent that never eats and rests as much as it can -- the maximum survivable
fast -- and it is
``MAX_ENERGY / (base_drain - rest_regen) + MAX_HEALTH / starvation_health_drain``,
18.718 s at the shipped rates. One biological year is ``365.25 days / t_real``
starvation-times, where ``t_real`` is the reference animal's own starvation limit:
26.089 on the 14-day wolf anchor, 91.3125 on the 4-day hare one. No arena units, no
tick rate. The two anchors are order-of-magnitude ethological figures and are **inputs,
not findings**, so the anchor is named beside every calendar claim; the starvation-time
column is anchor-free and is the honest primary unit.

**Naive lengthening, and it must be.** Q1's energy-matched arm cannot answer this:
uniform scaling stretches ``t_starve`` and the episode by the same factor, so the
fraction of a year covered does not move. The only route to calendar time is to keep
the metabolism and extend the episode, which is what this module does.

**The metabolism is the SHIPPED one for every arm, including the C1 arms that were
trained at half rates, and that is a deliberate off-distribution replay.** The
biological year is defined on the shipped clock -- 4,884 decision steps -- so measuring
a C1 policy against it requires the shipped clock. Two disclosures follow and neither is
left implicit:

* Every policy here is evaluated on an episode 12x to 24x longer than the one it trained
  on, and the C1 policies are additionally evaluated at twice the metabolic rates they
  saw. This is the caveat ``viewer_behaviour_probe.build_env`` raises. **It does
  not invalidate C2**, because the constraint under test is structural rather than
  behavioural: **no policy can eat prey that were never born.** The predator requirement
  is ~176-260 kills against a prey supply that starts at 8 and grows only by birth, and
  no amount of off-distribution skill creates a prey.
* The shipped metabolism is read from ``configs/default.yaml`` and asserted against each
  M9 run's own recorded block, so "shipped" is a file rather than six literals. The
  worst defect Milestone 7 shipped was one uncovered line in exactly this position --
  a replay that silently used the wrong config and completed at exit 0 -- and
  ``test_the_year_replay_runs_every_arm_at_the_shipped_metabolism`` pins this one.

**C3 is the uniform-random control**, on the identical layouts, because a number a
random policy reproduces is not a finding.

Run: ``python -m scripts.c2_biological_year`` (add ``--layouts N`` to shorten).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.algorithms.mappo import ACTION_DIM, EVAL_SEED_BAND, TEAMS, TrainerConfig
from src.envs.core_env import DECISION_HZ, ApexMatrixEnv, starvation_time
from src.envs.observation import PREDATOR, PREY
from src.visualization.run_loader import (
    load_team_policies,
    resolve_carcass_config,
    resolve_env_config,
    resolve_identity_config,
    resolve_metabolism_config,
    resolve_reproduction_config,
    resolve_traits_config,
)

SHIPPED_CONFIG = Path("configs/default.yaml")
RUNS = Path("runs")
SEEDS = (0, 1, 2)
LAYOUTS = 30
# The twelve arms, tagged by which milestone trained them. The tag is a **column of the
# printed table** -- see :func:`format_row`; for a while it reached only the JSON while
# this comment claimed otherwise. It is printed because a C1 row
# and an M9 row are NOT comparable to each other: the C1 policies trained at 400 steps
# and half metabolism, the M9 policies at 200 and shipped. They are replayed under
# identical conditions here, so the replay is comparable; what produced the weights is
# not, and one column cannot say both.
#
# Single tokens with no spaces, so the column survives the delivered-scale fence: that
# fence counts whitespace-separated fields, and a two-word cell reads as two columns.
ARMS = (
    ("m9_stage_a", "M9_200step"),
    ("m9_stage_b", "M9_200step"),
    ("c1a_unpaid", "C1_400step"),
    ("c1b_paid", "C1_400step"),
)
# Real-world starvation limits, in days. **Inputs, not findings**, and both are
# order-of-magnitude ethological figures. State the anchor beside every calendar claim.
ANCHORS = {"wolf": 14.0, "hare": 4.0}
YEAR_DAYS = 365.25
# The predator kill requirement over one year on the wolf anchor, from section 1.3a:
# each predator needs 9.5/s x 488.4 s - 100 = 4,540 energy at capture_energy 70 = 64.9
# kills, ~260 for a team of four; resting the whole time only lowers it to ~176.
KILLS_REQUIRED = (176, 260)
# And the prey the ecosystem was predicted ever to hold: 8 at spawn plus 14-23 births.
PREY_EVER_PREDICTED = (22, 31)


def year_steps(anchor: str = "wolf") -> int:
    """Return one biological year in decision steps, on ``anchor``, from the config.

    Computed from ``configs/default.yaml`` rather than quoted, so a config edit moves
    the horizon instead of silently invalidating it. The arithmetic is
    ``365.25 d / anchor`` starvation-times times ``t_starve`` times ``DECISION_HZ``,
    and at the shipped rates -- ``t_starve`` 18.718 s, 26.089 starvation-times to the
    wolf year -- that is **4,884** steps.

    Rounded **up**, and the direction is the semantic: surviving a year means surviving
    at least a year, so the cap is the smallest whole number of decisions that covers
    one. The exact product is 4,883.38 steps. On the hare anchor the same arithmetic
    gives **17,092** (exact product 17,091.83); a 17,094 recorded earlier was an
    arithmetic slip. Nothing in Stage C runs on the hare cap.
    """
    shipped = TrainerConfig.load(SHIPPED_CONFIG).metabolism
    starvations = YEAR_DAYS / ANCHORS[anchor]
    return math.ceil(starvations * starvation_time(shipped) * DECISION_HZ)


def in_starvation_times(steps: float) -> float:
    """Return ``steps`` decision steps as starvation-times on the shipped clock."""
    shipped = TrainerConfig.load(SHIPPED_CONFIG).metabolism
    return (steps / DECISION_HZ) / starvation_time(shipped)


def build_year_env(run: str, cap: int) -> ApexMatrixEnv:
    """Return the run's own arena, at the SHIPPED metabolism and a year-long cap.

    Every block except the metabolism and the episode length is resolved from the run's
    own artifacts, exactly as ``viewer_behaviour_probe.build_env`` does and for the same
    reason: a policy stepped through an arena whose roster, traits, carcass rule or
    identity channel differs from the one it trained in produces behaviour that means
    nothing. Two blocks are deliberately NOT the run's own, and both are the point:

    * ``metabolism`` is the shipped one, because a biological year is defined on the
      shipped starvation clock. Replacing this line with ``resolve_metabolism_config``
      would measure the C1 arms against a year twice as long as the one being reported,
      and every number would still print.
    * ``max_cycles`` is a year rather than the 200 or 400 the run trained at. The
      episode still ends at extinction; the cap only stops it being cut short.
    """
    config = resolve_env_config(run)
    return ApexMatrixEnv(
        num_predators=config.num_predators,
        num_prey=config.num_prey,
        num_obstacles=config.num_obstacles,
        num_food=config.num_food,
        max_cycles=cap,
        arena_size=config.arena_size,
        metabolism=TrainerConfig.load(SHIPPED_CONFIG).metabolism,
        traits=resolve_traits_config(run),
        carcass=resolve_carcass_config(run),
        identity=resolve_identity_config(run),
        reproduction=resolve_reproduction_config(run),
    )


def replay(run: str, cap: int, layouts: int, random_actions: bool) -> list[dict]:
    """Play ``layouts`` held-out episodes and return one record per episode.

    Args:
        run: Run directory, e.g. ``runs/m9_stage_a/seed0``.
        cap: ``max_cycles`` for the replay.
        layouts: How many layouts from the ``EVAL_SEED_BAND`` to run.
        random_actions: Ignore the policies and act uniformly at random. This is C3.

    Returns:
        One dict per episode carrying the steps survived, the extinction steps, the
        the prey that ever existed, and the generation depth reached.
    """
    device = torch.device("cpu")
    environment = build_year_env(run, cap)
    policies = None if random_actions else load_team_policies(run, device=device)
    rng = np.random.default_rng(0)
    records: list[dict] = []
    for index in range(layouts):
        # Seeded per episode, so this replay reproduces exactly on a re-run. The action
        # is a Gaussian sample from the process-wide torch generator, so without this
        # every figure below would depend on how many episodes had been played before
        # it, and a reader re-running the command would not get the printed table.
        torch.manual_seed(EVAL_SEED_BAND + index)
        observations, _ = environment.reset(seed=EVAL_SEED_BAND + index)
        world = environment.world
        start = {team: int(world.team_rows(team).size) for team in TEAMS}
        captures = 0
        steps = 0
        extinct: dict[str, int | None] = {team: None for team in TEAMS}
        while environment.agents:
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
            captures += sum(info["captures"] for info in infos.values())
            for team in TEAMS:
                if extinct[team] is None and not world.team_rows(team).size:
                    extinct[team] = steps
        counters = environment.reproduction_counters
        births = {
            # ``.get``, because the counter holds a team only once something was born
            # into it: an absent team is a team with no births, which is a different
            # statement from a zero and is why the mapping is not pre-filled.
            team: sum(counters.births_by_generation.get(team, {}).values())
            for team in TEAMS
        }
        records.append(
            {
                "layout": EVAL_SEED_BAND + index,
                "steps": steps,
                "captures": captures,
                "births": births,
                # Every Prey that ever drew breath: the starting roster plus every one
                # born. This is the supply the predator requirement is measured against,
                # and it is a *count of animals* rather than a population at a moment --
                # a prey that was born and eaten still existed.
                "prey_ever": start[PREY] + births[PREY],
                "predator_ever": start[PREDATOR] + births[PREDATOR],
                "extinct_at": extinct,
                "survivors": {team: int(world.team_rows(team).size) for team in TEAMS},
                "max_generation": {
                    team: int(world.generation[world.team_rows(team, False)].max())
                    for team in TEAMS
                },
                "reached_year": steps >= cap,
            }
        )
    environment.close()
    return records


def check_the_shipped_metabolism_is_the_m9_arms_own(arms: tuple) -> None:
    """Assert the shipped block this replay imposes is what the M9 arms trained under.

    Not decoration. The C1 arms are deliberately replayed off their own metabolism, so
    "the replay uses the shipped rates" cannot be checked against the runs in general --
    and an assertion that only ever compares a config with itself proves nothing. The M9
    arms are the half where the two must agree, so they are the half checked here, and
    if they ever stop agreeing then ``configs/default.yaml`` moved and every biological
    figure in this project moved with it.
    """
    shipped = TrainerConfig.load(SHIPPED_CONFIG).metabolism
    for arm, _ in arms:
        if not arm.startswith("m9_"):
            continue
        for seed in SEEDS:
            run = str(RUNS / arm / f"seed{seed}")
            assert resolve_metabolism_config(run) == shipped, (
                f"{run} did not train at the shipped metabolism, so the biological "
                "year this replay measures against is not the one derived from the "
                "shipped starvation clock."
            )


HEADER = (
    f"{'arm':11s} {'seed':4s} {'pol':5s} {'trained_at':11s} {'median':>7s} {'min':>6s} "
    f"{'max':>6s} {'t_starve':>9s} {'wolf_d':>7s} {'hare_d':>7s} {'kills':>7s} "
    f"{'preyEver':>9s} {'gen':>4s} {'toYear':>7s} {'year?':>6s}"
)


def format_row(arm: str, seed: int, tag: str, tally: dict, cap: int) -> str:
    """Return one table line, so the fence in the tests can measure a REAL one.

    Split out for the same reason C1's is: a print collision is invisible until two
    columns touch, and the widths that matter are the DELIVERED ones. Here that is a
    4,884 step median beside a 4-digit kill count, which
    ``test_the_year_table_survives_a_delivered_scale_row`` supplies.
    """
    starvations = tally["starvation_times_median"]
    return (
        f"{arm:11s} {seed:<4d} {tag:5s} {tally['trained_under']:11s} "
        f"{tally['steps_median']:7.1f} "
        f"{tally['steps_min']:6d} {tally['steps_max']:6d} "
        f"{starvations:9.3f} {tally['days_wolf']:7.2f} "
        f"{tally['days_hare']:7.2f} {tally['kills_per_episode']:7.2f} "
        f"{tally['prey_ever_per_episode']:9.2f} "
        f"{tally['max_generation']:4d} {tally['steps_median'] / cap:7.3f} "
        f"{('YES' if tally['layouts_reaching_the_year'] else 'no'):>6s}"
    )


def row(
    arm: str, seed: int, tag: str, records: list[dict], cap: int, milestone: str
) -> dict:
    """Print one arm-seed line and return the tallies behind it.

    Median and full range, never a mean alone: the distribution of an extinction time is
    not symmetric and a mean over 30 layouts would hide the layout that lasted longest,
    which is the one the year verdict actually turns on.

    ``milestone`` is a **printed column**, not a comment. This table puts M9 rows and C1
    rows next to each other, and they were trained in different arenas -- 200 steps at
    shipped metabolism against 400 at half. The replay conditions are identical, so the
    rows are comparable *as replays*; what produced the weights is not comparable at
    all, and the standing rule here is that the incomparability is repeated wherever a
    table is printed rather than left in the file's header. For a while it reached only
    the JSON, under a comment claiming it was printed on every row.
    """
    steps = [record["steps"] for record in records]
    median = statistics.median(steps)
    kills = sum(record["captures"] for record in records) / len(records)
    prey_ever = sum(record["prey_ever"] for record in records) / len(records)
    depth = max(max(record["max_generation"].values()) for record in records)
    reached = sum(record["reached_year"] for record in records)
    starvations = in_starvation_times(median)
    tally = {
        "arm": arm,
        "seed": seed,
        "policy": tag,
        "layouts": len(records),
        "steps_median": median,
        "steps_min": min(steps),
        "steps_max": max(steps),
        "starvation_times_median": starvations,
        "days_wolf": starvations * ANCHORS["wolf"],
        "days_hare": starvations * ANCHORS["hare"],
        "kills_per_episode": kills,
        "prey_ever_per_episode": prey_ever,
        "max_generation": depth,
        "layouts_reaching_the_year": reached,
        "trained_under": milestone,
        "episodes": records,
    }
    print(format_row(arm, seed, tag, tally, cap))
    return tally


def main(argv: list[str] | None = None) -> int:
    """Replay every arm at a year-long cap, print the table, write the tallies."""
    parser = argparse.ArgumentParser(description="Stage C, Q2: the biological year.")
    parser.add_argument("--layouts", type=int, default=LAYOUTS)
    parser.add_argument(
        "--out",
        default="results/stage_c_c2_tallies.json",
        help="Where the raw tallies are written. runs/ has never been in version "
        "control, so anything left there is unauditable.",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="Restrict to these arm names, for a partial re-run.",
    )
    arguments = parser.parse_args(argv)
    arms = tuple(
        entry for entry in ARMS if arguments.arms is None or entry[0] in arguments.arms
    )
    check_the_shipped_metabolism_is_the_m9_arms_own(arms)

    cap = year_steps("wolf")
    shipped = TrainerConfig.load(SHIPPED_CONFIG).metabolism
    print(
        f"One biological year = {YEAR_DAYS / ANCHORS['wolf']:.2f} starvation-times on "
        f"the wolf anchor = {cap} decision steps, at t_starve "
        f"{starvation_time(shipped):.3f} s. Computed from configs/default.yaml."
    )
    print(
        "Both anchors are order-of-magnitude ethological INPUTS, not findings. The "
        "starvation-time column is anchor-free and is the primary unit."
    )
    print(
        "Every policy here is replayed OFF the distribution it trained on -- 200 or "
        "400 training steps against a 4,884 step evaluation -- and the C1 arms are "
        "additionally replayed at twice the metabolic rates they saw. The constraint "
        "under test is structural: no policy can eat prey that were never born."
    )
    print()
    print(HEADER)
    print("-" * len(HEADER))
    started = time.perf_counter()
    tallies: list[dict] = []
    for arm, milestone in arms:
        for seed in SEEDS:
            run = str(RUNS / arm / f"seed{seed}")
            for tag, random_actions in (("C2", False), ("C3", True)):
                records = replay(run, cap, arguments.layouts, random_actions)
                tallies.append(row(arm, seed, tag, records, cap, milestone))
    print()
    check_every_control_replayed_the_same_arena(tallies)
    verdict(tallies, cap)
    payload = {
        "year_steps": cap,
        "t_starve_s": starvation_time(shipped),
        "anchors_days": ANCHORS,
        "kills_required": list(KILLS_REQUIRED),
        "prey_ever_predicted": list(PREY_EVER_PREDICTED),
        "layouts": arguments.layouts,
        "arms": tallies,
    }
    Path(arguments.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\ntallies: {arguments.out}   ({time.perf_counter() - started:.1f} s)")
    return 0


# Columns a checkpoint cannot reach. A uniform-random policy reads no weights, so under
# one arena these must agree to the last bit across all twelve arm-seeds. Anything not
# here is left out on purpose rather than by omission -- add one and say why.
CONTROL_COLUMNS = (
    "steps_median",
    "steps_min",
    "steps_max",
    "prey_ever_per_episode",
    "kills_per_episode",
)


def check_every_control_replayed_the_same_arena(tallies: list[dict]) -> None:
    """Assert every C3 control is bit-identical, because every arm gets one arena.

    **This is the guard that catches Milestone 7's worst defect in its Stage C form.**
    A uniform-random policy reads no observation and no reward rule, and every block
    replay resolves is identical across the four arms except ``offspring_credit``, which
    touches only the reward. So all twelve controls run the same layouts with the same
    action stream and must agree to the last step. If the metabolism were resolved per
    run instead of imposed -- ``resolve_metabolism_config(run)`` in place of the shipped
    block in :func:`build_year_env` -- the C1 controls would starve at half rate and
    this would fire. Without it every number still prints and the table reports two
    different arenas under one heading.

    **Asserted, never printed.** In Milestone 7 this same guard printed in one
    direction where it should have raised, which is how a fake success gets published.
    """
    controls = [entry for entry in tallies if entry["policy"] == "C3"]
    if len(controls) < 2:
        return
    reference = controls[0]
    for entry in controls[1:]:
        for column in CONTROL_COLUMNS:
            assert entry[column] == reference[column], (
                f"the uniform-random control of {entry['arm']} seed{entry['seed']} "
                f"disagrees with {reference['arm']} seed{reference['seed']} on "
                f"{column!r}: {entry[column]} against {reference[column]}. A random "
                "policy cannot read a checkpoint, and every arm is supposed to be "
                "replayed in the same arena here -- shipped metabolism, year-long cap, "
                "identical roster. Either an arm is being replayed under different "
                "physics, or the control is not a control."
            )


def verdict(tallies: list[dict], cap: int) -> None:
    """Print the explicit "1 Simulated Year" verdict this question is asked for."""
    trained = [entry for entry in tallies if entry["policy"] == "C2"]
    control = [entry for entry in tallies if entry["policy"] == "C3"]
    reached = sum(entry["layouts_reaching_the_year"] for entry in trained)
    episodes = sum(entry["layouts"] for entry in trained)
    longest = max(entry["steps_max"] for entry in trained)
    best = max(entry["starvation_times_median"] for entry in trained)
    kills = max(entry["kills_per_episode"] for entry in trained)
    prey = max(entry["prey_ever_per_episode"] for entry in trained)
    print(
        f"1 SIMULATED YEAR: {'YES' if reached else 'NO'}.  "
        f"{reached} of {episodes} trained episodes reached {cap} decision steps; "
        f"the longest ran {longest}."
    )
    print(
        f"  Best arm-seed median: {best:.3f} starvation-times = "
        f"{best * ANCHORS['wolf']:.2f} wolf-days = {best * ANCHORS['hare']:.2f} "
        f"hare-days, against the {YEAR_DAYS / ANCHORS['wolf']:.2f} starvation-times a "
        f"year needs -- {100 * best * ANCHORS['wolf'] / YEAR_DAYS:.2f}% of one."
    )
    print(
        f"  Kills achieved, best arm-seed: {kills:.2f} per episode against the "
        f"{KILLS_REQUIRED[0]}-{KILLS_REQUIRED[1]} a predator team needs to eat for a "
        f"year -- a factor of {KILLS_REQUIRED[0] / kills:.1f}x to "
        f"{KILLS_REQUIRED[1] / kills:.1f}x short."
        if kills
        else "  Kills achieved, best arm-seed: 0.00 per episode."
    )
    print(
        f"  Prey that ever existed, best arm-seed: {prey:.2f} per episode against the "
        f"{PREY_EVER_PREDICTED[0]}-{PREY_EVER_PREDICTED[1]} predicted."
    )
    if control:
        control_best = max(entry["starvation_times_median"] for entry in control)
        print(
            f"  Uniform-random control (C3), best arm-seed median: {control_best:.3f} "
            f"starvation-times. A number the control reproduces is not a finding."
        )


if __name__ == "__main__":
    sys.exit(main())
