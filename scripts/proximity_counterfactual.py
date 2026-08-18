"""Price the two retired proximity terms against the policy that never got paid them.

``PACK_PROXIMITY_COEF`` and ``HERD_PROXIMITY_COEF`` are both 0.0 as of Milestone 3b,
so ``scripts/reward_decomposition.py`` correctly reports both terms as exactly zero
and the question "how much did zeroing them actually remove?" has no answer there.
This answers it, and it is the instrument behind the B4 control's headline figure, so
it lives here rather than in a scratch file.

The geometry comes from the shipped ``pack_proximity_bonuses`` and
``herd_proximity_bonuses`` -- the same functions ``compute_rewards`` calls -- priced
at the values the coefficients carried *before* they were zeroed. Counterfactual and
control therefore run through one code path, which is the only way the comparison
means anything.

**Both denominators are printed, and they disagree in direction**, which is the whole
reason for printing them. Measured on ``runs/m3b_wolves/seed0`` over 30 held-out
layouts, the herd term would have paid 4.853 per prey-episode for the trained policy
against 4.541 for a uniform random one -- but only **0.0287 per live prey-step against
0.0336**. Per step the random policy earns *more*; the per-episode figure inverts
solely because trained prey survive 168.9 live steps against 135.1. A term that looks
like a reward for cohesion is a reward for being alive, and which of those you
conclude depends entirely on which denominator you quote. This project has already
published a share wrong by exactly its roster size.

Normalization of the headline column is **per agent per episode with the full roster
as the denominator**, matching ``summary.json``'s ``*_return`` and
``scripts/reward_decomposition.py``.

The Milestone 3b figures above stand as the record of what was measured; that run's
checkpoint is no longer loadable, because 3c widened the observation and the
centralized state and ``run_loader`` refuses pre-3c weights by width.

Run: ``python -m scripts.proximity_counterfactual runs/m3c_sight/seed0 30``
"""

import sys

import numpy as np
import torch

from src.envs.core_env import ACTION_DIM
from src.envs.observation import PREDATOR, PREY
from src.envs.rewards import herd_proximity_bonuses, pack_proximity_bonuses
from src.visualization.run_loader import load_team_policies, resolve_env_config

from scripts.reward_decomposition import build_env

RETIRED_PACK_COEF = 0.05
RETIRED_HERD_COEF = 0.5
EVAL_SEED_START = 900_000


def measure(run, episodes, random_actions):
    config = resolve_env_config(run)
    roster = {PREDATOR: config.num_predators, PREY: config.num_prey}
    policies = None if random_actions else load_team_policies(run)
    torch.manual_seed(0)
    env = build_env(run)
    rng = np.random.default_rng(0)
    totals = {PREDATOR: 0.0, PREY: 0.0}
    live_steps = {PREDATOR: 0, PREY: 0}
    for index in range(episodes):
        observations, _ = env.reset(seed=EVAL_SEED_START + index)
        while env.agents:
            live = set(env.agents)
            if policies is None:
                actions = {
                    a: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                    for a in env.agents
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
                        policy.act_from_observations(subset, deterministic=False)
                    )
            observations, _, _, _, _ = env.step(actions)
            world = env.world
            predators = world.team_rows(PREDATOR)
            prey = world.team_rows(PREY)
            totals[PREDATOR] += float(
                RETIRED_PACK_COEF * pack_proximity_bonuses(world)[predators].sum()
            )
            totals[PREY] += float(
                RETIRED_HERD_COEF * herd_proximity_bonuses(world)[prey].sum()
            )
            live_steps[PREDATOR] += int(predators.size)
            live_steps[PREY] += int(prey.size)
    env.close()
    return {
        team: (
            totals[team] / (roster[team] * episodes),
            totals[team] / max(live_steps[team], 1),
            live_steps[team] / (roster[team] * episodes),
        )
        for team in (PREDATOR, PREY)
    }


if __name__ == "__main__":
    run, episodes = sys.argv[1], int(sys.argv[2])
    for label, is_random in (("trained/sampled", False), ("uniform random", True)):
        result = measure(run, episodes, is_random)
        for team, (per_agent_ep, per_live_step, steps) in result.items():
            coef = RETIRED_PACK_COEF if team == PREDATOR else RETIRED_HERD_COEF
            print(
                f"{label:16s} {team:9s} coef {coef:<5} "
                f"would-have-paid {per_agent_ep:7.3f}/agent-episode  "
                f"{per_live_step:.4f}/live agent-step  "
                f"({steps:.1f} live steps per agent-episode)"
            )
