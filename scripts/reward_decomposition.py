"""Split a run's episode return into named reward components, with denominators.

This is the instrument that produces the headline number of Milestone 3a -- what
fraction of a team's return a coordination term is paying -- and it exists in
``scripts/`` rather than in a scratch file because three different answers to that
question were once in circulation (45.7%, 57.8%, 55.3% for the predator pack term)
with nothing shipped that could adjudicate between them.

**Why it prints two denominators and a normalization banner.** The 3.3% share once
reported for the pack term was wrong by exactly 4.00x: a per-agent numerator over a
team-total denominator, the roster size. The true figure is 13.3%. That class of
error is not caught by reading, so this script states its normalization in its own
output, prints the per-agent and team-total columns side by side, and computes every
share from a matched pair.

**How the split is obtained.** By calling the shipped reward functions, never by
re-deriving them. Each component is the difference between two calls to
``predator_reward`` / ``prey_reward`` that differ in exactly one input -- the
coordination term is the two-call difference on ``pack_bonus`` / ``herd_bonus``, and
the event terms are differences on a ``RewardEvents`` field. A re-implementation
would be a second copy of the reward function to keep in step, and the first thing
it would stop agreeing with is the thing it is measuring.

The split is therefore exact by construction, and it is checked rather than
asserted to be: every step, the components are summed and compared against the
reward ``ApexMatrixEnv.step`` actually returned. The maximum residual over the whole
measurement is printed.

Run: ``python -m scripts.reward_decomposition --run runs/<experiment>/seed0``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.envs.core_env import ACTION_DIM, ApexMatrixEnv, MetabolismConfig
from src.envs.observation import PREDATOR, PREY, AgentState, WorldState
from src.envs.rewards import (
    RewardEvents,
    herd_proximity_bonuses,
    pack_proximity_bonuses,
    predator_reward,
    prey_reward,
)
from src.visualization.run_loader import (
    load_team_policies,
    resolve_env_config,
    resolve_metabolism_config,
    resolve_carcass_config,
    resolve_traits_config,
)

# Default run, and the evaluation seed band the trainer scores itself on
# (``EVAL_SEED_BAND`` in src/algorithms/mappo.py), so the layouts are the same
# held-out ones summary.json's final_eval was measured on.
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
EVAL_SEED_START = 900_000
DEFAULT_EPISODES = 12

# Print order per team. Death components come last because they are exclusive with
# everything above them: a dead agent's step pays only its death.
COMPONENT_ORDER: dict[str, tuple[str, ...]] = {
    PREDATOR: ("capture", "pack", "end_energy", "energy_decay", "starvation"),
    PREY: (
        "survival",
        "graze",
        "evasion",
        "herd",
        "end_energy",
        "starvation",
        "predation",
    ),
}

NORMALIZATION = """\
NORMALIZATION -- read this before quoting any share below.

Every value is PER AGENT PER EPISODE:  team component sum / roster / episodes.
That is the normalization summary.json's *_return already uses: the trainer
accumulates a team's return as  rewards.sum() / runner.n_team, and n_team is the
FULL roster, not the living count. A team TOTAL is the per-agent figure times the
roster. The two must never be divided into each other -- doing exactly that is how
a 13.3% share was once reported as 3.3%, an error of exactly the roster size. Both
columns are printed so any such mismatch is visible in the output itself.

Denominators, both reported because they answer different questions:
  %net    share of the team's NET per-agent return, i.e. of the *_return figure.
          Collapses when returns collapse, so it can rise with nothing changing.
  %gross  share of GROSS POSITIVE reward: the sum of max(component, 0) over every
          agent-step, so penalties do not shrink the denominator."""


def _predator_split(
    agent: AgentState, world: WorldState, events: RewardEvents, pack_bonus: float
) -> dict[str, float]:
    """Return one Predator-step's reward split into components.

    ``pack`` is the two-call difference: the same call with and without the
    encirclement bonus, so it is the coefficient times the bonus with no second
    copy of that arithmetic anywhere. Since Milestone 3b that coefficient is 0.0,
    so the column is expected to read exactly zero -- printing it rather than
    dropping it is what makes the control visible in the output itself.

    ``capture`` is ``CAPTURE_REWARD * capture_credit``, i.e. this predator's share of
    the kills it helped make and not a whole capture per kill. ``end_energy`` is the
    truncation payout, non-zero on exactly one step of an episode.
    """
    total = predator_reward(agent, world, events, pack_bonus=pack_bonus)
    if events.starved:
        return {"starvation": total}
    without_pack = predator_reward(agent, world, events, pack_bonus=0.0)
    without_banked = predator_reward(
        agent, world, replace(events, final_energy=0.0), pack_bonus=0.0
    )
    bare = predator_reward(agent, world, RewardEvents(), pack_bonus=0.0)
    return {
        "capture": without_banked - bare,
        "pack": total - without_pack,
        "end_energy": without_pack - without_banked,
        "energy_decay": bare,
    }


def _prey_split(
    agent: AgentState, world: WorldState, events: RewardEvents, herd_bonus: float
) -> dict[str, float]:
    """Return one Prey-step's reward split into components.

    Predation is tested before starvation, matching ``prey_reward``: a death pays
    only its own penalty, and if both were ever flagged predation wins.
    """
    total = prey_reward(agent, world, events, herd_bonus=herd_bonus)
    if events.captured:
        return {"predation": total}
    if events.starved:
        return {"starvation": total}
    without_herd = prey_reward(agent, world, events, herd_bonus=0.0)
    banked_off = replace(events, final_energy=0.0)
    without_banked = prey_reward(agent, world, banked_off, herd_bonus=0.0)
    without_graze = prey_reward(
        agent, world, replace(banked_off, grazed=False), herd_bonus=0.0
    )
    bare = prey_reward(agent, world, RewardEvents(), herd_bonus=0.0)
    return {
        "survival": bare,
        "graze": without_banked - without_graze,
        "evasion": without_graze - bare,
        "herd": total - without_herd,
        "end_energy": without_herd - without_banked,
    }


def decompose_step(
    world: WorldState, events: dict[str, RewardEvents]
) -> dict[str, dict[str, float]]:
    """Return every agent's reward for one step, split into named components.

    The bonuses come from the same two whole-team functions ``compute_rewards``
    calls, so the totals reproduce what the environment returned exactly rather
    than approximately.
    """
    pack = pack_proximity_bonuses(world)
    herd = herd_proximity_bonuses(world)
    index = world.agent_index
    agents = world.agents
    split: dict[str, dict[str, float]] = {}
    for agent_id, agent_events in events.items():
        row = index[agent_id]
        if world.is_predator[row]:
            split[agent_id] = _predator_split(
                agents[agent_id], world, agent_events, float(pack[row])
            )
        else:
            split[agent_id] = _prey_split(
                agents[agent_id], world, agent_events, float(herd[row])
            )
    return split


def events_from_infos(infos: dict[str, dict]) -> dict[str, RewardEvents]:
    """Rebuild the exact ``RewardEvents`` the environment scored, from ``infos``."""
    return {
        agent_id: RewardEvents(
            captures=int(info["captures"]),
            capture_credit=float(info["capture_credit"]),
            damage_dealt=float(info["damage_dealt"]),
            grazed=bool(info["grazed"]),
            evaded_strike=bool(info["evaded_strike"]),
            captured=bool(info["captured"]),
            starved=bool(info["starved"]),
            final_energy=float(info["final_energy"]),
        )
        for agent_id, info in infos.items()
    }


class Decomposition:
    """Accumulate reward components per team over a set of episodes."""

    def __init__(self, rosters: dict[str, int]) -> None:
        self.rosters = dict(rosters)
        self.totals: dict[str, dict[str, float]] = {
            team: defaultdict(float) for team in rosters
        }
        self.net = {team: 0.0 for team in rosters}
        # Sum of max(component, 0) over every agent-step. The denominator that
        # does not shrink when penalties grow.
        self.gross_positive = {team: 0.0 for team in rosters}
        self.episodes = 0
        self.agent_steps = 0
        self.max_residual = 0.0

    def add_step(
        self,
        world: WorldState,
        infos: dict[str, dict],
        rewards: dict[str, float],
    ) -> None:
        """Decompose one step and check the split against the returned rewards."""
        split = decompose_step(world, events_from_infos(infos))
        for agent_id, components in split.items():
            row = world.agent_index[agent_id]
            team = PREDATOR if world.is_predator[row] else PREY
            for name, value in components.items():
                self.totals[team][name] += value
                self.gross_positive[team] += max(value, 0.0)
            paid = sum(components.values())
            self.net[team] += paid
            self.max_residual = max(
                self.max_residual, abs(paid - float(rewards[agent_id]))
            )
            self.agent_steps += 1

    def per_agent_episode(self, team: str, value: float) -> float:
        """Scale a team total to the per-agent, per-episode normalization."""
        return value / (self.rosters[team] * max(self.episodes, 1))


def build_env(run: str) -> ApexMatrixEnv:
    """Return an arena matching the run's own config: metabolism, traits, carcass."""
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
    )


def run_episode(
    env: ApexMatrixEnv,
    tally: Decomposition,
    policies: dict | None,
    seed: int,
    rng: np.random.Generator,
    sample: bool,
) -> None:
    """Play one episode, decomposing every step's rewards as they are returned."""
    observations, _ = env.reset(seed=seed)
    while env.agents:
        live = set(env.agents)
        if policies is None:
            actions = {
                agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                for agent_id in env.agents
            }
        else:
            actions = {}
            for team, policy in policies.items():
                subset = {
                    key: value
                    for key, value in observations.items()
                    if key in live and key.startswith(team)
                }
                actions.update(
                    policy.act_from_observations(subset, deterministic=not sample)
                )
        observations, rewards, _, _, infos = env.step(actions)
        tally.add_step(env.world, infos, rewards)
    tally.episodes += 1


def _share(value: float, denominator: float) -> str:
    """Return ``value`` as a percentage of ``denominator``, or ``n/a`` at zero.

    A near-zero denominator is reported as ``n/a`` rather than as a large
    percentage: a share of a return that collapsed to nothing is not a measurement.
    """
    if abs(denominator) < 1e-9:
        return "n/a"
    return f"{100.0 * value / denominator:.1f}%"


def _print_team(team: str, tally: Decomposition) -> None:
    """Print one team's component table, both denominators alongside."""
    roster = tally.rosters[team]
    net = tally.per_agent_episode(team, tally.net[team])
    gross = tally.per_agent_episode(team, tally.gross_positive[team])
    print()
    print(f"{team}  roster {roster}  episodes {tally.episodes}")
    print(
        f"  {'component':<15}{'per agent-ep':>14}{'team total':>13}"
        f"{'%net':>9}{'%gross':>9}"
    )
    for name in COMPONENT_ORDER[team]:
        value = tally.per_agent_episode(team, tally.totals[team].get(name, 0.0))
        print(
            f"  {name:<15}{value:>14.4f}{value * roster:>13.4f}"
            f"{_share(value, net):>9}{_share(value, gross):>9}"
        )
    print(f"  {'-' * 58}")
    print(
        f"  {'net return':<15}{net:>14.4f}{net * roster:>13.4f}"
        f"{'100.0%':>9}{_share(net, gross):>9}"
    )
    print(
        f"  {'gross positive':<15}{gross:>14.4f}{gross * roster:>13.4f}"
        f"{_share(gross, net):>9}{'100.0%':>9}"
    )


def _print_summary_cross_check(
    run: str, tally: Decomposition, random_actions: bool = False
) -> None:
    """Compare this script's net return against the run's own summary.json.

    Not expected to agree to the digit: summary.json's recorded block averages the
    trainer's own episode count with its own action draw. What is being checked is
    that the denominator this script divides by is the same *quantity* the recorded
    return is -- which is precisely what went wrong once.

    **The block is selected by mode.** ``--random`` measures a uniform random policy,
    and comparing that against ``final_eval`` -- the *trained* recorded return -- put
    two different quantities on one line and printed the gap between them as though
    it were a discrepancy in one. ``summary.json`` carries
    ``baseline_uniform_random``, measured by the trainer on the same seed band, which
    is the block a random measurement belongs beside.

    Args:
        run: Run directory holding ``summary.json``.
        tally: The decomposition just measured.
        random_actions: The measurement was taken under uniform random actions.
    """
    path = Path(run) / "summary.json"
    if not path.exists():
        return
    block = "baseline_uniform_random" if random_actions else "final_eval"
    final = json.loads(path.read_text(encoding="utf-8")).get(block, {})
    if not final:
        return
    print()
    print(
        f"cross-check against summary.json['{block}'], same quantity from two "
        "places (per agent-episode;"
    )
    print(
        f"  the digits differ because summary.json averages "
        f"{final.get('episodes', 0):.0f} episodes with its own draw, this run "
        f"{tally.episodes}):"
    )
    for team in (PREDATOR, PREY):
        recorded = final.get(f"{team}_return")
        if recorded is None:
            continue
        measured = tally.per_agent_episode(team, tally.net[team])
        print(
            f"  {team:<9} summary.json {recorded:8.3f}   this script {measured:8.3f}"
            f"   diff {measured - float(recorded):+7.3f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the decomposition."""
    parser = argparse.ArgumentParser(
        description="Split a run's return into named reward components."
    )
    parser.add_argument(
        "--run", default=RUN, help="Run directory holding checkpoint.pt."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Held-out layouts to measure, from the evaluation seed band.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Take the mean action. The default samples, matching the trainer's "
        "own evaluation and therefore summary.json.",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Ignore the checkpoint and act uniformly at random. The control: a "
        "share that is the same here is not a property of the policy.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for torch and the random control."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the reward decomposition for one run, with both denominators."""
    arguments = build_arg_parser().parse_args(argv)
    run = arguments.run
    config = resolve_env_config(run)
    metabolism: MetabolismConfig = resolve_metabolism_config(run)
    policies = None if arguments.random else load_team_policies(run)
    mode = (
        "random"
        if arguments.random
        else ("trained/det" if arguments.deterministic else "trained/sampled")
    )

    # Seed torch too, or the sampled column is a different draw every invocation
    # and the numbers quoted from it cannot be reproduced.
    torch.manual_seed(arguments.seed)
    env = build_env(run)
    tally = Decomposition({PREDATOR: config.num_predators, PREY: config.num_prey})
    rng = np.random.default_rng(arguments.seed)
    for index in range(arguments.episodes):
        run_episode(
            env,
            tally,
            policies,
            EVAL_SEED_START + index,
            rng,
            sample=not arguments.deterministic,
        )
    env.close()

    print(
        f"{run}: {tally.episodes} held-out layouts from seed {EVAL_SEED_START}, "
        f"arena {config.arena_size} m, mode {mode}"
    )
    print(f"metabolism {metabolism}")
    print()
    print(NORMALIZATION)
    for team in (PREDATOR, PREY):
        _print_team(team, tally)
    print()
    print(
        f"exactness: max |sum of components - the reward step() returned| = "
        f"{tally.max_residual:.3e} over {tally.agent_steps:,} agent-steps"
    )
    _print_summary_cross_check(run, tally, random_actions=arguments.random)
    return 0


if __name__ == "__main__":
    sys.exit(main())
