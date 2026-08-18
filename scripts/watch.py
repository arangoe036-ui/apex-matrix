"""Watch a trained policy drive the arena, with debug overlays.

Viewer Phase 1: a replay debugger, not a demo. It exists to answer a question
``captures/episode`` cannot. The trained predators went from 1.19 to 5.09 captures
per episode, and that single number is equally consistent with pack hunting, with
camping the food nodes Prey have to visit, and
with a turning circle that happens to sweep the strike arc efficiently. Only one
of those is interesting, and reward shaping cannot be judged against a metric
nobody can interpret.

Run it::

    python -m scripts.watch --run runs/exp1_predators_vs_frozen_prey/seed0
    python -m scripts.watch --random

The arena is read from the run's own ``checkpoint.pt`` or ``summary.json``, never
from a default: a policy trained at 80 m stepped through a 200 m arena sees
observations off its training distribution and its behaviour means nothing.

A run with no saved weights is an error, not a fallback to random actions. The
whole point of ``--random`` being a separate, labelled mode is that random
behaviour must never be mistaken for trained behaviour.

Controls are drawn on screen; see ``KEY_LEGEND`` in ``src/envs/core_env.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pygame
import torch
from numpy.typing import NDArray

from src.agents.actor_critic import ACTION_DIM, ActorCritic, default_device
from src.algorithms.mappo import TEAMS, TrainerConfig
from src.envs.core_env import (
    OVERLAY_ORDER,
    TRIGGER_THRESHOLD,
    ApexMatrixEnv,
    short_id,
)
from src.envs.observation import PREDATOR
from src.visualization.run_loader import (
    MissingCheckpointError,
    RunConfigError,
    load_team_policies,
    resolve_env_config,
    resolve_identity_config,
    resolve_metabolism_config,
    resolve_carcass_config,
    resolve_reproduction_config,
    resolve_roster_size,
    resolve_traits_config,
    trained_teams,
)
from src.visualization.viewer_state import (
    TrailBuffer,
    TriggerStats,
    ViewerState,
    detect_strikes,
)

MIN_FPS = 1.0
MAX_FPS = 30.0
# Deliberately below the 10 Hz decision rate. Real time is the wrong speed for
# reading intent; the point of this instrument is comprehension, not fidelity.
DEFAULT_FPS = 5.0
# Layout seeds outside both the training band (100000+) and the held-out
# evaluation band (900000+), so watching never silently reuses a training layout.
WATCH_SEED_BAND = 500_000


class Viewer:
    """Drive the arena one decision step at a time and draw it with overlays."""

    def __init__(
        self,
        env: ApexMatrixEnv,
        policies: dict[str, ActorCritic] | None,
        state: ViewerState,
        deterministic: bool,
        seed: int,
    ) -> None:
        """Wire the environment, the acting policies and the view state.

        Args:
            env: Arena to drive. Constructed with ``render_mode=None`` on
                purpose; see :meth:`_draw`.
            policies: One policy per team, or ``None`` for uniform random
                actions.
            state: View state the renderer reads.
            deterministic: Act on the distribution mean rather than a sample.
            seed: First episode's layout seed; later episodes increment it.
        """
        self.env = env
        self.policies = policies
        self.state = state
        self.deterministic = deterministic
        self.seed = seed
        self.episode = 0
        self._rng = np.random.default_rng(seed)
        predators = [
            agent_id
            for agent_id in env.possible_agents
            if agent_id.startswith(PREDATOR)
        ]
        self.predator_slot = {agent_id: slot for slot, agent_id in enumerate(predators)}
        self.triggers = TriggerStats.empty(len(predators))
        self.observations: dict[str, NDArray[np.float32]] = {}
        self._single_step = False
        env.render_overlays = state
        state.trails = TrailBuffer(len(env.possible_agents))

    # --- Episode lifecycle --------------------------------------------------

    def reset(self) -> None:
        """Start a fresh episode on the next layout seed."""
        self.observations, _ = self.env.reset(seed=self.seed + self.episode)
        self.state.reset_episode()
        self.triggers.reset()
        self.state.selected = self.env.possible_agents[0]
        self.state.trails.record(self.env.world.positions, self.env.world.alive)

    def _actions(self) -> dict[str, NDArray[np.float32]]:
        """Return one action per live agent, from the policies or at random.

        The random branch reproduces ``MAPPOTrainer._run_episode``'s baseline
        exactly -- uniform over every channel of ``[-1, 1]`` -- so ``--random``
        here is the same baseline ``summary.json`` reports, not an approximation
        of it.

        Both branches act only for ``env.agents``. ``step`` returns observations
        for the agents that were alive when it *started*, so the dict still holds
        a row for anything that died during it; acting on those rows would put a
        forward pass and a trigger-statistics tick behind a corpse.
        """
        live = set(self.env.agents)
        if self.policies is None:
            return {
                agent_id: self._rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(
                    np.float32
                )
                for agent_id in self.env.agents
            }
        actions: dict[str, NDArray[np.float32]] = {}
        for team, policy in self.policies.items():
            subset = {
                agent_id: observation
                for agent_id, observation in self.observations.items()
                if agent_id in live and agent_id.startswith(team)
            }
            actions.update(
                policy.act_from_observations(subset, deterministic=self.deterministic)
            )
        return actions

    def step(self) -> None:
        """Advance one decision step and fold the outcome into the view state."""
        state = self.state
        world = self.env.world
        state.age_flashes()

        actions = self._actions()
        for agent_id, action in actions.items():
            slot = self.predator_slot.get(agent_id)
            if slot is None:
                continue
            self.triggers.live_steps[slot] += 1
            if float(action[3]) > TRIGGER_THRESHOLD:
                self.triggers.trigger_steps[slot] += 1

        self.observations, rewards, _, _, infos = self.env.step(actions)

        strikes = detect_strikes(world, infos)
        state.note_strikes(strikes)
        for row, hit in strikes.items():
            slot = self.predator_slot[world.agent_ids[row]]
            self.triggers.attempts[slot] += 1
            self.triggers.hits[slot] += int(hit)

        state.captures += sum(int(info["captures"]) for info in infos.values())
        state.grazes += sum(1 for info in infos.values() if info["grazed"])
        state.evasions += sum(1 for info in infos.values() if info["evaded_strike"])
        state.selected_reward = float(rewards.get(state.selected or "", 0.0))
        state.trails.record(world.positions, world.alive)

    def report_episode(self) -> None:
        """Print the trigger-discipline table for the episode that just ended.

        Captures alone cannot separate aiming from spraying. ``trigger`` is the
        fraction of live steps the predator commanded the strike channel above
        threshold and ``hit`` is the fraction of its *resolved* attempts that
        landed -- attempts being far fewer than trigger pulls, because the
        10-step cooldown swallows the rest.
        """
        stats = self.triggers
        print(
            f"\nepisode {self.episode} (layout seed {self.seed + self.episode}) "
            f"step {self.env.world.step}: "
            f"captures {self.state.captures}  grazes {self.state.grazes}  "
            f"evasions {self.state.evasions}"
        )
        for agent_id, slot in self.predator_slot.items():
            print(
                f"  {short_id(agent_id)}  live {stats.live_steps[slot]:4d}  "
                f"trigger {stats.duty_cycle[slot]:5.1%}  "
                f"attempts {stats.attempts[slot]:3d}  "
                f"hits {stats.hits[slot]:3d}  "
                f"hit rate {stats.hit_rate[slot]:5.1%}"
            )

    # --- Presentation -------------------------------------------------------

    def _draw(self) -> None:
        """Draw one frame.

        ``render_mode`` is switched on only for the duration of this call.
        Leaving it on ``"human"`` would make ``env.step`` auto-render at the end
        of every step, drawing a frame whose overlays still describe the previous
        step -- and the strike flash in particular has to land on the frame the
        strike resolved on, or it points at where the predator used to be. The
        alternative was a flag in ``step``, and the step path is not to be
        touched.
        """
        self.env.render_mode = "human"
        try:
            self.env.render()
        finally:
            self.env.render_mode = None

    def _cycle_selection(self) -> None:
        """Advance the selection to the next living agent, roster order."""
        roster = self.env.possible_agents
        alive = [
            agent_id
            for agent_id in roster
            if bool(self.env.world.alive[self.env.world.agent_index[agent_id]])
        ]
        if not alive:
            self.state.selected = None
            return
        if self.state.selected in alive:
            position = alive.index(self.state.selected)
            self.state.selected = alive[(position + 1) % len(alive)]
        else:
            self.state.selected = alive[0]

    def _handle_key(self, key: int) -> bool:
        """Apply one keypress. Returns ``False`` when the viewer should quit."""
        state = self.state
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            state.paused = not state.paused
        elif key == pygame.K_PERIOD:
            state.paused = True
            self._single_step = True
        elif key == pygame.K_LEFTBRACKET:
            state.fps = max(MIN_FPS, state.fps - 1.0)
        elif key == pygame.K_RIGHTBRACKET:
            state.fps = min(MAX_FPS, state.fps + 1.0)
        elif key == pygame.K_TAB:
            self._cycle_selection()
        elif key == pygame.K_r:
            self.episode += 1
            self.reset()
        elif pygame.K_1 <= key < pygame.K_1 + len(OVERLAY_ORDER):
            state.toggle(OVERLAY_ORDER[key - pygame.K_1])
        return True

    def run(self, episodes: int | None = None) -> None:
        """Drive episodes until the window is closed or ``episodes`` are done."""
        self.reset()
        self._draw()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self._handle_key(event.key)
            if not running:
                break

            if self.state.paused and not self._single_step:
                self._draw()
                continue
            self._single_step = False

            self.step()
            self._draw()
            if not self.env.agents:
                self.report_episode()
                self.episode += 1
                if episodes is not None and self.episode >= episodes:
                    break
                self.reset()
                self._draw()


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the viewer."""
    parser = argparse.ArgumentParser(description="Watch Apex Matrix policies act.")
    parser.add_argument(
        "--run",
        default=None,
        help="Run directory, e.g. runs/exp1_predators_vs_frozen_prey/seed0.",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Act uniformly at random. The measured baseline, labelled as such.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Arena config for --random without --run. Ignored when --run is given, "
        "which always supplies its own arena.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of taking the distribution mean.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Layout seed offset.")
    parser.add_argument(
        "--fps", type=float, default=DEFAULT_FPS, help="Initial playback rate."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Stop after this many episodes; runs until Esc by default.",
    )
    parser.add_argument("--device", default=None, help="Override the compute device.")
    return parser


def _policy_label(run_dir: str | Path, deterministic: bool) -> str:
    """Describe on screen which teams are trained and how they are acting.

    A frozen team's weights are its random initialization. Calling that
    "trained" is exactly the confusion this milestone exists to remove, so the
    label states it per team.

    The per-team statement and the acting mode come *first* and the run path
    last. Label length is set by the run directory name and so is unbounded here,
    and :func:`src.envs.core_env.fit_text` shortens the label from the right when
    it will not fit; this ordering is what makes the part it can drop the path --
    which the caller also prints in full to stdout -- rather than the claim about
    whether these weights were ever trained.
    """
    trained = trained_teams(run_dir)
    teams = " ".join(
        f"{team[:4]}:{'TRAINED' if trained.get(team) else 'frozen'}" for team in TEAMS
    )
    mode = "det" if deterministic else "sampled"
    return f"{teams} {mode}  {Path(run_dir).parent.name}/{Path(run_dir).name}"


def main(argv: list[str] | None = None) -> int:
    """Open the viewer. Returns a process exit code."""
    arguments = build_arg_parser().parse_args(argv)
    if arguments.run is None and not arguments.random:
        print("nothing to watch: pass --run <dir> or --random.")
        return 2

    if arguments.run is not None:
        try:
            env_config = resolve_env_config(arguments.run)
            metabolism = resolve_metabolism_config(arguments.run)
            traits = resolve_traits_config(arguments.run)
            carcass = resolve_carcass_config(arguments.run)
            # Milestone 8's channel and Milestone 9's roster, resolved per run for the
            # reason the other four are: the Milestone 9 arms carry
            # ``identity visible: false`` and 12 dormant slots, so watching one under
            # the shipped defaults would switch a channel on that its policy never saw
            # and put it in an arena that cannot reproduce. Fixing only the loader's
            # width would have turned a refusal into exactly that silent replay, which
            # is the worst failure mode this project has had.
            identity = resolve_identity_config(arguments.run)
            reproduction = resolve_reproduction_config(arguments.run)
        except RunConfigError as error:
            print(f"cannot watch {arguments.run}: {error}")
            return 1
        source = f"{arguments.run} (the run's own config)"
    else:
        trainer_config = TrainerConfig.load(arguments.config)
        env_config = trainer_config.env
        metabolism = trainer_config.metabolism
        traits = trainer_config.traits
        carcass = trainer_config.carcass
        identity = trainer_config.identity
        reproduction = trainer_config.reproduction
        source = arguments.config

    policies: dict[str, ActorCritic] | None = None
    label = "RANDOM baseline"
    if not arguments.random:
        device = (
            torch.device(arguments.device) if arguments.device else default_device()
        )
        try:
            policies = load_team_policies(
                arguments.run,
                # The ROSTER, not the live population. See
                # ``run_loader.resolve_roster_size``: this line read
                # ``num_predators + num_prey`` and that is 12 against a Milestone 9
                # roster of 24, so every M9 checkpoint was refused here as if it
                # predated Milestone 9.
                num_agents=resolve_roster_size(arguments.run),
                device=device,
            )
            label = _policy_label(arguments.run, not arguments.stochastic)
        except (MissingCheckpointError, RunConfigError) as error:
            # Exit rather than fall back to random actions. Random behaviour
            # mistaken for trained behaviour is the single most expensive
            # misreading this instrument could produce.
            print(f"cannot watch {arguments.run}: {error}")
            return 1
        print(f"policies on {device}")

    print(f"arena from {source}: {env_config}")
    # Metabolic rates are part of "which arena", not a detail: they decide
    # whether what is on screen can starve. Printed for the same reason the
    # arena is.
    print(f"metabolism: {metabolism}")
    # Traits decide who is faster and whether a still Prey can be seen, which is
    # "which arena" as surely as the arena size is.
    print(f"traits: {traits}")
    # And the carcass rule, which decides whether the two predators converging on
    # screen are each earning a whole capture or halving one between them.
    print(f"carcass: {carcass}")
    # And whether the acting agent can see which animal it is, and whether the arena
    # has sexes and dormant slots in it -- "which arena" as surely as the arena size is.
    print(f"identity: {identity}")
    print(f"reproduction: {reproduction}")
    print(f"acting as: {label}")

    env = ApexMatrixEnv(
        num_predators=env_config.num_predators,
        num_prey=env_config.num_prey,
        num_obstacles=env_config.num_obstacles,
        num_food=env_config.num_food,
        max_cycles=env_config.max_cycles,
        arena_size=env_config.arena_size,
        render_mode=None,
        metabolism=metabolism,
        traits=traits,
        carcass=carcass,
        identity=identity,
        reproduction=reproduction,
    )
    state = ViewerState(
        fps=min(max(arguments.fps, MIN_FPS), MAX_FPS), policy_label=label
    )
    viewer = Viewer(
        env=env,
        policies=policies,
        state=state,
        deterministic=not arguments.stochastic,
        seed=WATCH_SEED_BAND + arguments.seed,
    )
    try:
        viewer.run(arguments.episodes)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
