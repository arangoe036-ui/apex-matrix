"""Dump viewer frames to PNG so the overlays can be inspected by eye.

Promoted out of scratch on one condition: it used to set ``policy_label`` to a
hand-made 14-character string. The real label is 60 to 68 characters, and that
substitution is why the provenance label's truncation survived a review whose
whole purpose was to look at these frames -- the tool that existed to expose the
defect concealed it. It now builds the label through
``scripts.watch._policy_label``, from the same run directory it is rendering, so
what lands in the PNG is what lands on screen.

Run: ``python -m scripts.viewer_frames det`` (or ``sampled``).

A third mode, ``demo``, writes a contiguous 15-second sequence rather than a
handful of milestone stills; see :func:`demo`.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pygame
import torch

from scripts.watch import _policy_label
from src.envs.core_env import DECISION_HZ, OVERLAY_ORDER, ApexMatrixEnv
from src.envs.observation import PREY
from src.visualization.run_loader import (
    load_team_policies,
    resolve_env_config,
    resolve_identity_config,
    resolve_metabolism_config,
    resolve_carcass_config,
    resolve_reproduction_config,
    resolve_roster_size,
    resolve_traits_config,
)
from src.visualization.viewer_state import TrailBuffer, ViewerState, detect_strikes

# Repointed by Milestone 3b, and repointed by 3a before that. The Viewer Phase 1
# checkpoint (runs/exp1_viewer_checkpointed/seed0) predates metabolism, so it
# carries no rates to rebuild an arena from and its policies never burned energy;
# rendering it in today's arena would show weights starving in a world they never
# trained in. The M3a checkpoint has the same problem for the opposite reason: its
# metabolism block predates the damage fields, so it is silently completed with
# today's defaults and would be rendered in an arena that can wound it.
# Repointed by Milestone 3d, and the run it names is the same policy. Adding
# ``strike_energy_cost`` to the metabolism block means every pre-3d run records an
# incomplete one, so ``resolve_metabolism_config`` now refuses ``runs/m3c_sight``
# exactly as it refuses ``runs/m3a_balance`` -- correctly, because a loader that
# decides for itself which missing rate is safe to default is the loader that
# already supplied four unsafe ones. Nothing is lost: at a price of 0.0 the swing
# charge is a no-op, and ``runs/m3d_cost_c000`` reproduces ``runs/m3c_sight`` in
# every training iteration, every evaluation episode and every weight --
# ``scripts/m3d_control_check.py`` is the assertion, not a claim in a comment.
# Repointed again, and this time the run it named could not be opened at all.
# Milestone 3c widened the observation to 155 and ``load_team_policies`` refuses
# runs/m3d_cost_c000 by name: "team 'predator' was trained on a 120-wide
# observation; this build uses 155." The tool that exists to expose viewer defects
# had been unopenable for four milestones, which is why nobody noticed the arena it
# builds is not the arena it loads (see build_env). Surveyed today, every seed of
# every directory under runs/: exactly four experiments load -- c1a_unpaid,
# c1b_paid, m9_stage_a, m9_stage_b, seeds 0/1/2 -- and 107 seed directories are
# refused, 97 on observation width (112-wide: m3a_balance, m3b_wolves,
# exp1_viewer_checkpointed; 120-wide: m3c_sight, every m3d_cost_*, m4_time_*,
# m5_hare_* and tune_*; 136-wide: m6_intent*, m7_carcass*; 144-wide: m8_identity*)
# and 10 for carrying no checkpoint at all (default_selfplay, exp1_*, exp2_*,
# exp3_degenerate_control).
# c1b_paid is chosen from those four for PREGNANCY COVERAGE, which is what the
# pregnancy indicator needs to have anything to draw: reproduction.enabled,
# gestation_steps
# 40, offspring_credit paid, max_cycles 400, and measured over full --stochastic
# episodes on layout seeds 900000/0/1/2/7 it is pregnant on four of the five
# (40, 40, 391, 0 and 58 pregnant-steps respectively). c1a_unpaid is the unpaid
# control of the same experiment and is the alternate, but it is the arm that showed
# no pregnancy at two of three layout seeds, so it is seed-fragile for this purpose.
RUN = "runs/c1b_paid/seed0"
OUT = "_frames"
# Fractions of the episode worth a frame even when nothing died on them, plus the
# last step. A FRACTION rather than a second literal set: the previous
# ``frozenset({30, 60, 120, 199})`` was built for a 200-cycle episode, and RUN is now
# a 400-cycle one, so the whole second half of every episode produced no milestone
# frame. At 200 these fractions reproduce that set exactly -- 30, 60, 120, 199 -- so
# nothing about the original choice is being second-guessed; only its staling is.
MILESTONE_FRACTIONS: tuple[float, ...] = (0.15, 0.30, 0.60)
# A clean FIFTEEN-SECOND demo: 15 s of arena is a frame count, because the
# policies decide at DECISION_HZ, so this many consecutive frames played
# back at that rate is the requested duration. The wall time to produce them is a
# different number and is printed by demo() rather than confused with this one.
DEMO_SECONDS = 15.0
DEMO_FRAMES = int(DEMO_SECONDS * DECISION_HZ)


def episode_milestones(max_cycles: int) -> frozenset[int]:
    """Return the steps worth a frame in an episode of ``max_cycles`` decision steps.

    Derived from the run's own length rather than hard-coded, so repointing ``RUN``
    cannot silently drop half the episode again.

    Args:
        max_cycles: Decision steps in the episode, from the run's own ``EnvConfig``.

    Returns:
        Steps at :data:`MILESTONE_FRACTIONS` of the episode plus its last step.
    """
    return frozenset(
        {int(max_cycles * fraction) for fraction in MILESTONE_FRACTIONS}
        | {max_cycles - 1}
    )


def build_env(run: str = RUN, render_mode: str | None = "rgb_array") -> ApexMatrixEnv:
    """Build the arena ``run`` was trained in, and assert that it is that arena.

    Split out of :func:`main` so the arena can be checked against the run without
    playing an episode; see ``test_the_frame_tool_builds_the_arena_it_loaded``.

    **All six resolvers, and the two that were missing are the reason this function
    exists.** This construction used to pass ``metabolism``, ``traits`` and ``carcass``
    and omit ``identity=`` and ``reproduction=``, so the env fell back
    to ``ReproductionConfig()`` -- ``enabled=False``, a 12-row roster against the
    run's 24, no sex, no dormant slots, no mating, and ``world.pregnant`` all-False
    forever -- and to the shipped ``IdentityConfig(visible=True)`` while every run
    this build can load recorded ``visible=False``. **Nothing raised.** The
    observation is 155 wide either way, so ``load_team_policies``' width gate passed
    by coincidence, and ``resolve_roster_size`` reads the run's config rather than
    the built env, so the roster mismatch was invisible too: a silent divergence
    between the run loaded and the arena drawn, arriving through the one door the
    width gate does not cover. ``scripts/watch.py`` passed all six and was correct.

    The assertions below are the check that would have caught it, and they are
    assertions rather than a print because a silent coincidence is what the defect
    was made of.

    Args:
        run: Run directory to rebuild the arena from.
        render_mode: Passed through to :class:`ApexMatrixEnv`; ``None`` for a build
            that is only going to be inspected.

    Returns:
        The env, verified against the run's own resolvers.
    """
    config = resolve_env_config(run)
    identity = resolve_identity_config(run)
    reproduction = resolve_reproduction_config(run)
    env = ApexMatrixEnv(
        num_predators=config.num_predators,
        num_prey=config.num_prey,
        num_obstacles=config.num_obstacles,
        num_food=config.num_food,
        max_cycles=config.max_cycles,
        arena_size=config.arena_size,
        render_mode=render_mode,
        metabolism=resolve_metabolism_config(run),
        traits=resolve_traits_config(run),
        carcass=resolve_carcass_config(run),
        identity=identity,
        reproduction=reproduction,
    )
    rows = resolve_roster_size(run)
    assert len(env.possible_agents) == rows, (
        f"{run} was trained over {rows} roster rows and the arena built for it has "
        f"{len(env.possible_agents)}; the difference is the dormant slots a birth "
        "activates, and no width gate in the load path can see it"
    )
    assert env.reproduction == reproduction, (env.reproduction, reproduction)
    assert env.identity == identity, (env.identity, identity)
    return env


def main(sample: bool, seed: int, tag: str) -> int:
    """Play one episode, saving a frame at fixed steps and at every capture."""
    config = resolve_env_config(RUN)
    torch.manual_seed(seed)
    policies = load_team_policies(RUN)
    env = build_env(RUN)
    milestones = episode_milestones(config.max_cycles)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    state.selected = "predator_0"
    # The real label, not a short stand-in. See the module docstring.
    state.policy_label = _policy_label(RUN, deterministic=not sample)
    print(f"label ({len(state.policy_label)} chars): {state.policy_label}")
    env.render_overlays = state

    observations, _ = env.reset(seed=seed)
    world = env.world
    state.trails.record(world.positions, world.alive)
    saved = 0
    Path(OUT).mkdir(exist_ok=True)
    while env.agents:
        live = set(env.agents)
        actions = {}
        for team, policy in policies.items():
            subset = {
                agent_id: observation
                for agent_id, observation in observations.items()
                if agent_id in live and agent_id.startswith(team)
            }
            actions.update(
                policy.act_from_observations(subset, deterministic=not sample)
            )
        state.age_flashes()
        prey_before = world.team_rows(PREY).copy()
        observations, rewards, _, _, infos = env.step(actions)
        state.note_strikes(detect_strikes(world, infos))
        state.captures += sum(int(info["captures"]) for info in infos.values())
        state.grazes += sum(1 for info in infos.values() if info["grazed"])
        state.evasions += sum(1 for info in infos.values() if info["evaded_strike"])
        state.selected_reward = float(rewards.get(state.selected or "", 0.0))
        state.trails.record(world.positions, world.alive)
        env.render()
        # Deaths **by predation**, from each victim's own death notice. Liveness
        # alone also counts the prey that starved, and a frame captioned as a kill
        # that shows nothing but a corpse in an empty corner is worse than no frame.
        killed = sum(
            1
            for row in prey_before
            if infos.get(world.agent_ids[row], {}).get("captured")
        )
        if world.step in milestones or (killed and saved < 4):
            name = f"{OUT}/{tag}_s{world.step:03d}{'_kill' if killed else ''}.png"
            pygame.image.save(env._screen, name)
            print("saved", name)
            saved += killed
    env.close()
    return 0


def demo(seed: int, tag: str, start: int) -> int:
    """Save a contiguous 15-second demo of the arena, one PNG per decision step.

    **Fifteen seconds is a frame count, not a wall time**: the arena decides at
    :data:`~src.envs.core_env.DECISION_HZ`, so 15 s of simulated arena is
    ``DEMO_FRAMES`` frames and playing them back at that rate is what makes it 15 s.
    The wall time this takes to produce is printed and is a different number.

    ``--stochastic`` is the only mode offered here rather than a flag: a
    deterministic policy can freeze an untrained team, and a demo of two teams
    standing still is not a demo of anything.

    Overlays: trails, bars and strike arcs on; sensor rays and targeting lines off.
    Pursuit needs the trail to read as a chase rather than as two dots, and the
    strike wedge is what tells a lunge from a near miss -- but a targeting line per
    agent is twelve lines over a twelve-agent arena and the rays belong to one
    selected animal, so both are clutter in a demo rather than instrumentation.

    Args:
        seed: Layout seed for ``reset``.
        tag: Filename prefix.
        start: Decision step the saved window opens on. Everything before it is
            stepped and rendered but not written, so the animals have moved and the
            trails have filled before the first saved frame.

    Returns:
        Process exit code.
    """
    # **The seed covers the POLICY, not only the layout.** ``reset(seed=...)`` fixes
    # the arena; under ``--stochastic`` the actions are sampled from torch's global
    # generator, which nothing here used to seed, so two runs of the same command
    # produced different episodes -- measured at captures 0/grazes 4 against captures
    # 1/grazes 5. A published artifact that cannot be regenerated is a figure without a
    # method, and this is the artifact a false HUD figure was once read off:
    # anyone re-rendering it would get a different episode and could not reproduce
    # the frame the claim came from. Sixteen scripts under
    # scripts/ already call torch.manual_seed for this reason; this one was the outlier.
    torch.manual_seed(seed)
    policies = load_team_policies(RUN)
    env = build_env(RUN)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    state.selected = None
    state.overlays = dict.fromkeys(OVERLAY_ORDER, False)
    for name in ("trails", "bars", "arcs"):
        state.overlays[name] = True
    state.policy_label = _policy_label(RUN, deterministic=False)
    env.render_overlays = state

    observations, _ = env.reset(seed=seed)
    world = env.world
    state.trails.record(world.positions, world.alive)
    directory = Path(OUT) / tag
    directory.mkdir(parents=True, exist_ok=True)
    saved = 0
    began = time.perf_counter()
    while env.agents and saved < DEMO_FRAMES:
        live = set(env.agents)
        actions = {}
        for team, policy in policies.items():
            subset = {
                agent_id: observation
                for agent_id, observation in observations.items()
                if agent_id in live and agent_id.startswith(team)
            }
            actions.update(policy.act_from_observations(subset, deterministic=False))
        state.age_flashes()
        observations, rewards, _, _, infos = env.step(actions)
        state.note_strikes(detect_strikes(world, infos))
        state.captures += sum(int(info["captures"]) for info in infos.values())
        state.grazes += sum(1 for info in infos.values() if info["grazed"])
        state.evasions += sum(1 for info in infos.values() if info["evaded_strike"])
        state.trails.record(world.positions, world.alive)
        env.render()
        if world.step >= start:
            pygame.image.save(env._screen, f"{directory}/{tag}_{saved:04d}.png")
            saved += 1
    elapsed = time.perf_counter() - began
    # Assert, never print, on the thing that would make the artefact wrong. A short
    # demo is a demo of an episode that ended, and that has to stop the tool rather
    # than be discovered by counting files afterwards.
    assert saved == DEMO_FRAMES, (
        f"the episode ended after {saved} of {DEMO_FRAMES} frames; the arena that "
        f"reached step {world.step} has "
        f"{int(world.alive.sum())} agents left, so there is no 15 s window here"
    )
    print(
        f"{saved} frames = {saved / DECISION_HZ:.1f} s of arena at "
        f"{DECISION_HZ:.0f} Hz, from step {start}, in {elapsed:.1f} s of wall time"
    )
    # The seed prints beside the frame count so a frame set names the command that
    # made it, rather than leaving that in a shell history nobody kept.
    print(f"seed {seed} (arena layout and torch action sampling), run {RUN}")
    print(
        f"events over the window: captures {state.captures} grazes {state.grazes} "
        f"evasions {state.evasions}; live {int(world.alive.sum())}"
    )
    print("written to", directory)
    env.close()
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "det"
    os.makedirs(OUT, exist_ok=True)
    layout = int(sys.argv[2]) if len(sys.argv) > 2 else 900000
    if mode == "demo":
        opens_at = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        raise SystemExit(demo(seed=layout, tag=f"demo{layout}", start=opens_at))
    raise SystemExit(main(sample=mode == "sampled", seed=layout, tag=f"{mode}{layout}"))
