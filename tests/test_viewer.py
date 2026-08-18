"""Tests for the replay viewer's logic: nothing here asserts about pixels.

Three things in Viewer Phase 1 can be silently wrong in a way that would make a
behavioural claim read off the screen untrustworthy, and they are what this file
covers:

* **Which arena.** A policy trained at 80 m watched in the project's default 200 m
  arena is a category error, so the resolution order -- checkpoint, then
  ``summary.json``, then refuse -- is pinned.
* **Which weights.** A run without saved weights must raise, never quietly act
  at random. That was the whole shape of a defect this viewer shipped with.
* **Which strike.** The strike-flash overlay classifies hit versus miss from the
  cooldown and ``infos``, and if that classification is wrong then the single most
  informative overlay lies.

Plus the trail ring buffer, which has the only non-trivial index arithmetic in
the viewer, and the HUD's *strings* -- not its pixels. Three findings live there:
the per-team death count, the width of the counts line, and the provenance label
that says whether these weights were ever trained.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.reward_decomposition import (
    Decomposition,
    _print_summary_cross_check,
)
from scripts.watch import _policy_label
from src.agents.actor_critic import OBS_DIM
from src.algorithms.mappo import (
    CHECKPOINT_NAME,
    TEAMS,
    MAPPOTrainer,
    TrainerConfig,
)
from src.envs.core_env import (
    AGENT_RADIUS,
    BIO_ANCHOR_DAYS,
    BIO_ANCHOR_NAME,
    COLOR_BACKGROUND,
    COLOR_BAR_BG,
    COLOR_COOLDOWN,
    COLOR_ENERGY,
    COLOR_EXHAUSTION_TICK,
    COLOR_HEALTH,
    COLOR_HUD,
    COLOR_OBSTACLE,
    COLOR_OBSTACLE_CORE,
    COLOR_OBSTACLE_REACH,
    COLOR_PREDATOR,
    COLOR_PREGNANT,
    COLOR_PREGNANT_DIM,
    COLOR_PREY,
    COLOR_STAMINA,
    COLOR_SELECTED,
    COLOR_WOUND,
    DECISION_HZ,
    HUD_LINE_STEP_PX,
    HUD_LINE_TOP_PX,
    HUD_PX,
    HUD_TEXT_PX,
    COLOR_LABEL_BG,
    LABEL_ELLIPSIS,
    LEGEND_STEP_PX,
    LEGEND_TOP_PX,
    PREDATOR_DRAW_SCALE,
    PREDATOR_SILHOUETTE,
    PREY_SILHOUETTE,
    STRIKE_ARC_COS,
    STRIKE_RANGE,
    TRIGGER_THRESHOLD,
    MetabolismConfig,
    ReproductionConfig,
    WINDOW_PX,
    ApexMatrixEnv,
    clamp_drawn_centre,
    label_origin,
    scale_metabolism,
    short_id,
    silhouette_points,
)
from src.envs.observation import (
    MAX_ENERGY,
    MAX_HEALTH,
    MAX_STAMINA,
    PREDATOR,
    PREY,
    SEX_FEMALE,
    SEX_NONE,
    STRIKE_COOLDOWN_STEPS,
    IdentityConfig,
)
from src.visualization.run_loader import (
    MissingCheckpointError,
    RunConfigError,
    resolve_metabolism_config,
    load_team_policies,
    resolve_env_config,
    resolve_identity_config,
    resolve_ppo_config,
    resolve_reproduction_config,
    resolve_roster_size,
    trained_teams,
)
from src.visualization.viewer_state import (
    FLASH_FRAMES,
    OVERLAY_ORDER,
    TrailBuffer,
    TriggerStats,
    ViewerState,
    detect_strikes,
)
from tests import fixtures

SEED = 7


def _hud_font_is_monospace() -> bool:
    """Whether the OS supplies the font the HUD is laid out in.

    ``_ensure_display`` asks for ``consolas`` by name. Windows ships it; Linux and
    macOS generally do not, and pygame silently substitutes its own proportional
    default rather than failing. Layout is unaffected -- every HUD line is measured
    in whatever font is actually drawn, so the fit assertions hold either way. What
    cannot run is the one test that exploits a constant advance width to enumerate
    every reachable state exactly instead of sampling it.
    """
    import pygame

    pygame.font.init()
    return pygame.font.match_font("consolas") is not None


HUD_FONT_IS_MONOSPACE = _hud_font_is_monospace()
MONOSPACE_ONLY = pytest.mark.skipif(
    not HUD_FONT_IS_MONOSPACE,
    reason=(
        "the HUD font 'consolas' is resolved from the operating system and is not "
        "installed here, so pygame substitutes a proportional default; this test "
        "enumerates states exactly by exploiting a constant advance width"
    ),
)


@pytest.fixture(scope="module")
def trained_trainer(tmp_path_factory: pytest.TempPathFactory) -> MAPPOTrainer:
    """Return the live trainer behind a real one-iteration run, after training.

    A hand-written payload would test the loader against this file's idea of the
    format rather than against the trainer's, which is the mismatch that leaves a
    checkpoint unloadable.

    The *trainer* is the fixture rather than just its directory, because the
    weights still in its memory are the only reference the checkpoint can be
    checked against that did not come out of the checkpoint. See
    :func:`test_loaded_policies_reproduce_the_trained_weights`.
    """
    root = tmp_path_factory.mktemp("runs")
    config = TrainerConfig.load("configs/default.yaml")
    config.training.runs_root = str(root)
    config.training.experiment = "viewer_fixture"
    config.training.iterations = 1
    config.training.episodes_per_iteration = 1
    config.training.baseline_episodes = 1
    config.training.eval_episodes = 1
    # Deliberately not the default arena, so a loader that ignores the run's own
    # config and falls back to a default cannot pass.
    config.env.arena_size = 64.0
    config.env.num_food = 5
    # Deliberately not the default 256 either. run_loader.resolve_ppo_config
    # exists because an actor built at the default width cannot hold weights
    # trained at another one, and at 256 that claim tests nothing: the fixture
    # would load whether or not the loader read the run's own config.
    config.ppo.hidden_dim = 128
    # Deliberately not the shipped metabolism either, for the same reason: at the
    # defaults, a loader that never read the run's own config would still pass
    # test_metabolism_comes_from_the_run_not_from_a_default.
    config.metabolism = MetabolismConfig(graze_energy=33.0, food_respawn_steps=9)
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    trainer.train()
    return trainer


@pytest.fixture(scope="module")
def trained_run(trained_trainer: MAPPOTrainer) -> Path:
    """Return the run directory of the trained fixture."""
    return trained_trainer.run_dir


# --- Which arena ------------------------------------------------------------


def test_env_config_comes_from_the_run_not_from_a_default(trained_run: Path) -> None:
    """The arena is read back exactly as trained, not from configs/default.yaml."""
    resolved = resolve_env_config(trained_run)
    assert resolved.arena_size == 64.0
    assert resolved.num_food == 5
    assert (
        resolved.arena_size != TrainerConfig.load("configs/default.yaml").env.arena_size
    )


def test_env_config_falls_back_to_summary_when_weights_are_gone(
    trained_run: Path, tmp_path: Path
) -> None:
    """A pre-checkpoint run still yields its arena, from summary.json alone.

    This is the state Milestone 2 left every run directory in, and the reason the
    fallback exists at all.
    """
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "summary.json").write_text(
        (trained_run / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert not (legacy / CHECKPOINT_NAME).exists()
    assert resolve_env_config(legacy).arena_size == 64.0


def test_env_config_prefers_the_checkpoint_over_summary(
    trained_run: Path, tmp_path: Path
) -> None:
    """When the two disagree the weights' own config wins.

    ``summary.json`` is rewritten by hand often enough (and by a later run into
    the same directory) that it is the less trustworthy of the two. The
    checkpoint cannot disagree with the weights beside it.
    """
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    summary = json.loads((trained_run / "summary.json").read_text(encoding="utf-8"))
    summary["config"]["env"]["arena_size"] = 200.0
    (mixed / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (mixed / CHECKPOINT_NAME).write_bytes((trained_run / CHECKPOINT_NAME).read_bytes())
    assert resolve_env_config(mixed).arena_size == 64.0


def test_a_directory_with_no_artifacts_refuses_to_guess(tmp_path: Path) -> None:
    """An empty run directory raises instead of inventing an arena."""
    with pytest.raises(RunConfigError, match="no environment config"):
        resolve_env_config(tmp_path)


def test_ppo_config_carries_the_width_the_weights_need(trained_run: Path) -> None:
    """hidden_dim is recovered from the run, not taken from the default width.

    The fixture trains at 128 precisely so this can fail. Asserted against the
    default 256 it held whether or not the loader ever read the run's config, and
    ``run_loader.resolve_ppo_config``'s stated reason for existing -- that an
    actor built at the wrong width cannot hold the weights -- went unexercised.
    """
    default_width = TrainerConfig.load("configs/default.yaml").ppo.hidden_dim
    resolved = resolve_ppo_config(trained_run).hidden_dim
    assert resolved == 128
    assert resolved != default_width


def test_the_loader_builds_the_actor_at_the_run_s_own_width(trained_run: Path) -> None:
    """The loaded actor's layers are the trained width, so the weights fit at all.

    This is the concrete consequence ``resolve_ppo_config`` is for: constructing
    the actor at the default 256 to hold 128-wide weights raises on a shape
    mismatch, which is why the width cannot be guessed.
    """
    policy = load_team_policies(trained_run, device=torch.device("cpu"))[PREDATOR]
    assert policy.actor.policy_head.in_features == 128
    assert policy.critic.value_head.in_features == 128


def test_metabolism_comes_from_the_run_not_from_a_default(trained_run: Path) -> None:
    """The rates a policy trained under are read back from the run's own artifacts.

    The fixture trains at a deliberately non-default ``graze_energy`` so this can
    fail: at the shipped 45.0 the assertion would hold whether or not the loader
    ever opened the checkpoint.
    """
    resolved = resolve_metabolism_config(trained_run)
    assert resolved.graze_energy == 33.0
    assert resolved.food_respawn_steps == 9
    assert resolved.graze_energy != MetabolismConfig().graze_energy
    # Fields the fixture did not name took the shipped values *and were recorded*, so
    # the run's own artifacts carry all of them. That is the distinction Milestone 3c
    # draws: defaults are legitimate when authoring a config and are then written
    # down, and are refused when a *recorded* block is missing them. See
    # test_a_run_recording_an_incomplete_metabolism_block_refuses_to_be_replayed.
    assert resolved.base_drain == MetabolismConfig().base_drain
    saved = json.loads((trained_run / "summary.json").read_text(encoding="utf-8"))
    assert set(saved["config"]["metabolism"]) == {
        entry.name for entry in fields(MetabolismConfig)
    }


def test_a_run_predating_metabolism_refuses_to_be_reconstructed(
    trained_run: Path, tmp_path: Path
) -> None:
    """A run with no metabolism block is an error, not today's rates by default.

    Milestone 2's policies never experienced an energy drain. Stepping them
    through an arena where they starve puts their observations off the training
    distribution, which is the one thing this module exists to prevent -- so the
    absence raises rather than quietly substituting a plausible number.
    """
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    summary = json.loads((trained_run / "summary.json").read_text(encoding="utf-8"))
    summary["config"].pop("metabolism")
    (legacy / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # The arena is still recoverable; only the metabolism is missing.
    assert resolve_env_config(legacy).arena_size == 64.0
    with pytest.raises(RunConfigError, match="no metabolism config"):
        resolve_metabolism_config(legacy)


def test_a_run_recording_an_incomplete_metabolism_block_refuses_to_be_replayed(
    trained_run: Path, tmp_path: Path
) -> None:
    """A missing *field* is refused as firmly as a missing section.

    Milestone 3a's guard caught the absent block; a missing field fell straight
    through to ``_from_mapping``'s dataclass defaults. Verified on the real
    directories: ``runs/m3a_balance/seed*`` record 11 of the 16 fields, and the loader
    silently supplied ``strike_damage=50.0``, ``health_regen=3.0``,
    ``health_regen_delay=20`` and ``wounded_speed_floor=0.4`` -- four Milestone 3b
    rates those policies never trained under. Replaying them measured a run that
    never happened.

    The error must name the fields, so the reader is not left to diff two dataclasses
    by hand. ``_from_mapping``'s defaults are deliberately untouched: leaving a rate
    out of a YAML file to take the shipped value is legitimate when authoring a
    config, which the test above covers.
    """
    partial = tmp_path / "partial"
    partial.mkdir()
    summary = json.loads((trained_run / "summary.json").read_text(encoding="utf-8"))
    block = summary["config"]["metabolism"]
    for name in ("strike_damage", "wounded_speed_floor"):
        block.pop(name)
    (partial / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # The block is present and mostly right, which is what makes this the harder case.
    assert block["graze_energy"] == 33.0
    with pytest.raises(RunConfigError, match="incomplete metabolism block"):
        resolve_metabolism_config(partial)
    with pytest.raises(RunConfigError, match="strike_damage"):
        resolve_metabolism_config(partial)
    with pytest.raises(RunConfigError, match="wounded_speed_floor"):
        resolve_metabolism_config(partial)
    # A complete block from the same run is accepted, so the guard is not refusing all.
    assert resolve_metabolism_config(trained_run).graze_energy == 33.0


# --- Which weights --------------------------------------------------------


def test_missing_weights_raise_rather_than_falling_back(tmp_path: Path) -> None:
    """No checkpoint is an error: silently acting at random is the failure."""
    (tmp_path / "summary.json").write_text('{"config": {}}', encoding="utf-8")
    with pytest.raises(MissingCheckpointError, match="no saved weights"):
        load_team_policies(tmp_path)


def test_a_checkpoint_trained_at_the_old_width_is_refused_by_name(
    trained_run: Path, tmp_path: Path
) -> None:
    """Milestone 3c invalidates every pre-3c checkpoint, loudly and specifically.

    The observation went from 112 to 120 and the centralized state from 6 to 7 floats
    per roster slot. A policy trained on the old widths has no valid meaning in this
    arena, and there is deliberately **no compatibility shim**: zero-padding stale
    weights into the new layout would produce plausible-looking behaviour from a
    network being fed a channel it never saw, which is exactly the class of error that
    made Milestone 3b's whole result void.

    So the refusal has to name the width rather than say "format mismatch". Both
    inputs are checked separately: a stale actor and a stale critic each raise, and
    each message carries the two numbers.
    """
    payload = torch.load(
        trained_run / CHECKPOINT_NAME, map_location="cpu", weights_only=True
    )
    hidden = payload["teams"][PREDATOR]["policy"]["actor.trunk.0.weight"].shape[0]

    stale_actor = tmp_path / "stale_actor"
    stale_actor.mkdir()
    for team in TEAMS:
        weights = payload["teams"][team]["policy"]
        weights["actor.trunk.0.weight"] = torch.zeros((hidden, OBS_DIM - 8))
    torch.save(payload, stale_actor / CHECKPOINT_NAME)
    with pytest.raises(RunConfigError, match=f"{OBS_DIM - 8}-wide observation"):
        load_team_policies(stale_actor, device=torch.device("cpu"))
    with pytest.raises(RunConfigError, match=f"this build uses {OBS_DIM}"):
        load_team_policies(stale_actor, device=torch.device("cpu"))

    # And the critic side, from a fresh copy of the payload.
    payload = torch.load(
        trained_run / CHECKPOINT_NAME, map_location="cpu", weights_only=True
    )
    stale_state = tmp_path / "stale_state"
    stale_state.mkdir()
    recorded = int(payload["state_dim"]) - 12
    payload["state_dim"] = recorded
    torch.save(payload, stale_state / CHECKPOINT_NAME)
    with pytest.raises(
        RunConfigError, match=f"records a {recorded}-wide centralized state"
    ):
        load_team_policies(stale_state, device=torch.device("cpu"))
    with pytest.raises(RunConfigError, match=f"this build builds {recorded + 12}"):
        load_team_policies(stale_state, device=torch.device("cpu"))

    # The unmodified run still loads, so the guard is not refusing everything.
    assert set(load_team_policies(trained_run, device=torch.device("cpu"))) == {
        PREDATOR,
        PREY,
    }


def test_loaded_policies_reproduce_the_trained_weights(
    trained_trainer: MAPPOTrainer, trained_run: Path
) -> None:
    """The reloaded policy is the policy that trained, not merely the file it read.

    Three assertions, and only the last two are about *training*.

    Comparing the loaded policy against ``checkpoint.pt`` is a tautology with
    respect to training: replace every saved tensor in
    ``MAPPOTrainer.save_checkpoint`` with ``torch.zeros_like`` and it stays green,
    because both sides then read zeros. That sabotage left 33 of 33 tests passing.
    It matters because ``checkpoint.pt`` is the entire fix for that failure --
    Milestone 2 persisted no weights at all -- and the sole input to every
    behavioural claim the viewer produces.

    So the file is also checked against the **in-memory trainer policy**: the
    weights PPO actually produced, which never travelled through the file. On
    fixed observations the two must agree exactly, and neither may be all zeros.
    A checkpoint that does not hold the trained weights now fails here whatever
    else it holds.
    """
    payload = torch.load(
        trained_run / CHECKPOINT_NAME, map_location="cpu", weights_only=True
    )
    policies = load_team_policies(trained_run, device=torch.device("cpu"))
    assert set(policies) == {PREDATOR, PREY}

    # 1. The load is faithful to the file.
    for team, policy in policies.items():
        saved = payload["teams"][team]["policy"]
        loaded = policy.state_dict()
        assert set(loaded) == set(saved)
        for name, tensor in saved.items():
            assert torch.equal(loaded[name].cpu(), tensor), f"{team}.{name}"

    # 2. The file is faithful to the weights still in the trainer.
    for team, policy in policies.items():
        trained = trained_trainer.runners[team].policy
        reference = {name: t.detach().cpu() for name, t in trained.state_dict().items()}
        loaded = policy.state_dict()
        assert set(loaded) == set(reference), team
        for name, tensor in reference.items():
            assert torch.equal(loaded[name].cpu(), tensor), f"{team}.{name} in memory"

    # 3. And they are not all zeros, which would satisfy (1) and (2) together
    #    only if the trainer itself were zeroed -- but says so out loud rather
    #    than leaving a zeroed checkpoint indistinguishable from a trained one.
    for team, policy in policies.items():
        assert any(
            bool(tensor.abs().sum() > 0) for tensor in policy.state_dict().values()
        ), f"{team} loaded an entirely zeroed policy"

    # 4. And they behave identically on fixed observations, which is what the
    #    viewer actually depends on: equal parameters that produced different
    #    actions would be a device or dtype fault, not a weights fault.
    observations = torch.as_tensor(
        np.linspace(-1.0, 1.0, 3 * OBS_DIM, dtype=np.float32).reshape(3, OBS_DIM)
    )
    for team, policy in policies.items():
        trained = trained_trainer.runners[team].policy
        with torch.no_grad():
            expected_mean, expected_std = trained.actor(observations.to(trained.device))
            mean, std = policy.actor(observations)
        assert torch.equal(mean, expected_mean.cpu()), f"{team} action mean"
        assert torch.equal(std, expected_std.cpu()), f"{team} action std"
        assert bool(mean.abs().sum() > 0), f"{team} means are identically zero"


def test_loaded_policies_are_in_eval_mode_and_act(trained_run: Path) -> None:
    """A loaded policy produces in-bounds actions for the run's own roster."""
    env_config = resolve_env_config(trained_run)
    policies = load_team_policies(trained_run, device=torch.device("cpu"))
    env = ApexMatrixEnv(
        num_predators=env_config.num_predators,
        num_prey=env_config.num_prey,
        num_obstacles=env_config.num_obstacles,
        num_food=env_config.num_food,
        max_cycles=env_config.max_cycles,
        arena_size=env_config.arena_size,
    )
    observations, _ = env.reset(seed=SEED)
    for team, policy in policies.items():
        assert not policy.training
        subset = {k: v for k, v in observations.items() if k.startswith(team)}
        actions = policy.act_from_observations(subset, deterministic=True)
        assert set(actions) == set(subset)
        stacked = np.stack(list(actions.values()))
        assert stacked.shape[1] == 4
        assert np.all(np.abs(stacked) <= 1.0)


def test_trained_teams_reports_the_frozen_side(tmp_path: Path) -> None:
    """A frozen team is reported frozen; its weights are its initialization."""
    config = TrainerConfig.load("configs/exp1_predators_vs_frozen_prey.yaml")
    config.training.runs_root = str(tmp_path)
    config.training.iterations = 0
    config.training.baseline_episodes = 1
    config.training.eval_episodes = 1
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    trainer.train()
    assert trained_teams(trainer.run_dir) == {PREDATOR: True, PREY: False}


# --- Which strike -----------------------------------------------------------


def test_the_random_decomposition_cross_checks_the_random_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--random`` is compared against the recorded random baseline, not the trained.

    ``scripts/reward_decomposition.py`` read ``final_eval`` unconditionally, so a
    ``--random`` measurement was printed beside the *trained* recorded return and the
    gap between two different quantities was labelled a discrepancy in one.
    ``summary.json`` carries ``baseline_uniform_random``, measured by the trainer on
    the same seed band, which is the block a random measurement belongs beside.

    The two blocks are given deliberately different returns, so selecting the wrong
    one prints the wrong number rather than the same one twice.
    """
    run = tmp_path / "decomposed"
    run.mkdir()
    (run / "summary.json").write_text(
        json.dumps(
            {
                "final_eval": {"episodes": 30, f"{PREDATOR}_return": 8.25},
                "baseline_uniform_random": {
                    "episodes": 30,
                    f"{PREDATOR}_return": -4.75,
                },
            }
        ),
        encoding="utf-8",
    )
    tally = Decomposition({PREDATOR: 4, PREY: 8})
    tally.episodes = 30
    tally.net[PREDATOR] = -4.75 * 4 * 30

    _print_summary_cross_check(str(run), tally, random_actions=True)
    random_output = capsys.readouterr().out
    assert "baseline_uniform_random" in random_output
    assert "final_eval" not in random_output
    assert "-4.750" in random_output
    assert "8.250" not in random_output
    # Measured against the block it belongs to, the difference is zero.
    assert "+0.000" in random_output

    _print_summary_cross_check(str(run), tally, random_actions=False)
    trained_output = capsys.readouterr().out
    assert "final_eval" in trained_output
    assert "8.250" in trained_output


def _duel_env() -> ApexMatrixEnv:
    """Return an obstacle-free, food-free arena for hand-placed strike geometry."""
    return ApexMatrixEnv(
        num_predators=2, num_prey=2, num_obstacles=0, num_food=0, max_cycles=50
    )


def _place(env: ApexMatrixEnv, agent_id: str, x: float, y: float, facing: float) -> int:
    """Park ``agent_id`` at rest at ``(x, y)`` facing ``facing``; return its row."""
    world = env.world
    row = world.agent_index[agent_id]
    world.positions[row] = (x, y)
    world.velocities[row] = (0.0, 0.0)
    world.orientations[row] = facing
    return row


def test_a_landed_strike_is_detected_as_a_hit() -> None:
    """A Prey inside the arc, trigger pulled: one attempt, classified as a hit.

    A landed strike is a hit **whether or not it killed**. Since Milestone 3b one
    strike wounds and two kill, so two of the three swings behind a lone kill report
    ``captures == 0``; a detector reading captures would draw them grey and report a
    hit rate a third of the truth. Point ``detect_strikes`` back at ``captures`` and
    this test fails on the very first swing, which is the one that proves the
    distinction exists.
    """
    env = _duel_env()
    env.reset(seed=SEED)
    predator = _place(env, "predator_0", 20.0, 20.0, 0.0)
    _place(env, "prey_0", 20.0 + STRIKE_RANGE * 0.5, 20.0, 0.0)
    strike = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    _, _, _, _, infos = env.step({"predator_0": strike})
    assert infos["predator_0"]["captures"] == 0, "one strike should wound, not kill"
    assert infos["predator_0"]["damage_dealt"] > 0.0
    assert detect_strikes(env.world, infos) == {predator: True}


def test_a_missed_strike_is_detected_and_distinguished() -> None:
    """A Prey behind the predator is outside the arc: an attempt, and a miss.

    Miss has to be visibly different from hit on screen -- a viewer that draws
    every trigger pull identically cannot tell aiming from spraying, which is the
    question the overlay exists for.
    """
    env = _duel_env()
    env.reset(seed=SEED)
    predator = _place(env, "predator_0", 20.0, 20.0, 0.0)
    # Directly behind: bearing -1, well below STRIKE_ARC_COS.
    _place(env, "prey_0", 20.0 - STRIKE_RANGE * 0.5, 20.0, 0.0)
    strike = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    _, _, _, _, infos = env.step({"predator_0": strike})
    assert infos["predator_0"]["captures"] == 0
    assert detect_strikes(env.world, infos) == {predator: False}


def test_a_prey_out_of_arc_but_in_range_is_a_miss_not_a_hit() -> None:
    """Range alone is not enough: the arc is what separates hit from miss."""
    env = _duel_env()
    env.reset(seed=SEED)
    env.world.orientations[:] = 0.0
    predator = _place(env, "predator_0", 40.0, 40.0, 0.0)
    # 80 degrees off the heading, inside STRIKE_RANGE. cos(80 deg) < cos(60 deg).
    angle = np.deg2rad(80.0)
    _place(
        env,
        "prey_0",
        40.0 + float(np.cos(angle)) * 3.0,
        40.0 + float(np.sin(angle)) * 3.0,
        0.0,
    )
    assert np.cos(angle) < STRIKE_ARC_COS
    strike = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    _, _, _, _, infos = env.step({"predator_0": strike})
    assert detect_strikes(env.world, infos) == {predator: False}


def test_a_trigger_pull_during_cooldown_is_not_an_attempt() -> None:
    """Held triggers do not count; only the swings the arena actually resolved.

    This is the whole basis of the spray-versus-aim reading. A predator holding
    the channel high resolves one attempt every ``STRIKE_COOLDOWN_STEPS`` steps --
    10, measured, not the 11 this docstring claimed through Milestone 3b -- and
    nothing on the steps between, and counting those as attempts would make every
    hit rate look ten times worse than it is.
    """
    env = _duel_env()
    env.reset(seed=SEED)
    predator = _place(env, "predator_0", 20.0, 20.0, 0.0)
    _place(env, "prey_0", 60.0, 60.0, 0.0)
    strike = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert strike[3] > TRIGGER_THRESHOLD

    attempts = 0
    # One cadence plus the step the second swing lands on: steps 1 and 11.
    for _ in range(STRIKE_COOLDOWN_STEPS + 1):
        _place(env, "predator_0", 20.0, 20.0, 0.0)
        _, _, _, _, infos = env.step({"predator_0": strike})
        detected = detect_strikes(env.world, infos)
        attempts += len(detected)
        assert set(detected) <= {predator}
    assert attempts == 2, "one swing on the first step, one when the cooldown expired"


def test_a_grazing_prey_is_never_reported_as_a_strike() -> None:
    """The Prey trigger channel is consumption, and must not flash a strike arc.

    The Prey cooldown is then forced to the striking value by hand. Without that,
    the assertion would hold for a detector with no team check at all -- nothing
    in the arena ever sets a Prey cooldown -- and the test would prove only that,
    not that Prey are excluded.
    """
    env = ApexMatrixEnv(
        num_predators=1, num_prey=1, num_obstacles=0, num_food=1, max_cycles=50
    )
    env.reset(seed=SEED)
    world = env.world
    prey_row = world.agent_index["prey_0"]
    world.positions[prey_row] = world.food_positions[0]
    world.velocities[prey_row] = (0.0, 0.0)
    consume = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    _, _, _, _, infos = env.step({"prey_0": consume})
    assert infos["prey_0"]["grazed"]
    assert detect_strikes(world, infos) == {}

    world.cooldown[prey_row] = STRIKE_COOLDOWN_STEPS
    assert detect_strikes(world, infos) == {}


def test_a_strike_with_no_infos_entry_raises_instead_of_reading_as_a_miss() -> None:
    """Absent input is an error, not a default of zero captures.

    ``infos.get(agent, {})`` classified a predator missing from ``infos`` as a
    miss, so a landed strike would have been drawn as a wasted one and the hit
    rate in the episode table would have been quietly wrong. Unreachable today --
    verified over 12 episodes -- which is exactly why it must raise: if the
    contract ever changes, silence would hide it.
    """
    env = _duel_env()
    env.reset(seed=SEED)
    predator = _place(env, "predator_0", 20.0, 20.0, 0.0)
    _place(env, "prey_0", 20.0 + STRIKE_RANGE * 0.5, 20.0, 0.0)
    strike = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    _, _, _, _, infos = env.step({"predator_0": strike})
    assert detect_strikes(env.world, infos) == {predator: True}
    with pytest.raises(KeyError, match="no entry"):
        detect_strikes(env.world, {})


# --- Trails -----------------------------------------------------------------


def test_trail_returns_positions_oldest_first() -> None:
    """A partly filled ring reports what was recorded, in time order."""
    trails = TrailBuffer(num_agents=2, capacity=5)
    for step in range(3):
        trails.record(
            np.array([[step, 0.0], [0.0, step]], dtype=np.float32),
            np.ones(2, dtype=bool),
        )
    assert len(trails) == 3
    assert trails.trail(0).tolist() == [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    assert trails.trail(1).tolist() == [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]


def test_trail_wraps_and_keeps_only_the_most_recent_slice() -> None:
    """Past capacity the oldest positions are dropped, not overwritten in place.

    A ring that mis-orders after wrapping draws a trail that jumps backwards,
    which would read as an agent teleporting rather than as an indexing bug.
    """
    trails = TrailBuffer(num_agents=1, capacity=4)
    for step in range(10):
        trails.record(np.array([[step, 0.0]], dtype=np.float32), np.ones(1, dtype=bool))
    assert len(trails) == 4
    assert trails.trail(0)[:, 0].tolist() == [6.0, 7.0, 8.0, 9.0]


def test_a_dead_agent_stops_extending_its_trail() -> None:
    """Dead slices are excluded, so no trail is drawn to a zeroed position.

    The world keeps a dead agent's row forever; a buffer that recorded it anyway
    would draw every corpse's trail collapsing onto the arena origin.
    """
    trails = TrailBuffer(num_agents=1, capacity=8)
    alive = np.ones(1, dtype=bool)
    for step in range(3):
        trails.record(np.array([[step, step]], dtype=np.float32), alive)
    dead = np.zeros(1, dtype=bool)
    for step in range(3, 6):
        trails.record(np.array([[step, step]], dtype=np.float32), dead)
    assert trails.trail(0)[:, 0].tolist() == [0.0, 1.0, 2.0]


def test_trail_storage_is_preallocated_and_never_grows() -> None:
    """Recording far past capacity allocates nothing further."""
    trails = TrailBuffer(num_agents=6, capacity=10)
    before = trails._positions.nbytes + trails._valid.nbytes
    for _ in range(500):
        trails.record(np.zeros((6, 2), dtype=np.float32), np.ones(6, dtype=bool))
    assert trails._positions.shape == (10, 6, 2)
    assert trails._positions.nbytes + trails._valid.nbytes == before


def test_trail_rejects_a_mismatched_roster_width() -> None:
    """A wrong-width slice raises the buffer's own error, not numpy's.

    The message is matched precisely on purpose. ``match="shape"`` also matches
    NumPy's "could not broadcast input array from shape ...", so the loose version
    of this test passed with the guard deleted -- it proved only that *something*
    objected, which is the failure mode of a test that reads fine.
    """
    trails = TrailBuffer(num_agents=3, capacity=4)
    with pytest.raises(ValueError, match=r"expected positions of shape \(3, 2\)"):
        trails.record(np.zeros((2, 2), dtype=np.float32), np.ones(2, dtype=bool))


def test_trail_capacity_must_be_positive() -> None:
    """A zero-length ring would disable the overlay silently."""
    with pytest.raises(ValueError, match="positive"):
        TrailBuffer(num_agents=2, capacity=0)


def test_clearing_a_trail_forgets_everything() -> None:
    """An episode reset leaves no trail from the previous episode's layout."""
    trails = TrailBuffer(num_agents=1, capacity=4)
    trails.record(np.ones((1, 2), dtype=np.float32), np.ones(1, dtype=bool))
    trails.clear()
    assert len(trails) == 0
    assert trails.trail(0).shape == (0, 2)


# --- View state and labels --------------------------------------------------


def test_every_overlay_toggles_independently() -> None:
    """Flipping one overlay leaves the other four alone."""
    state = ViewerState()
    assert set(state.overlays) == set(OVERLAY_ORDER)
    for name in OVERLAY_ORDER:
        before = dict(state.overlays)
        state.toggle(name)
        assert state.overlays[name] is not before[name]
        for other in OVERLAY_ORDER:
            if other != name:
                assert state.overlays[other] == before[other]
        state.toggle(name)
        assert state.overlays == before


def test_an_unknown_overlay_name_is_not_created() -> None:
    """A typo'd key does not quietly add an overlay nothing draws."""
    state = ViewerState()
    state.toggle("nonexistent")
    assert "nonexistent" not in state.overlays


def test_a_missed_strike_flashes_as_a_miss_and_a_hit_as_a_hit() -> None:
    """note_strikes carries each strike's hit flag through unchanged.

    Every other flash test uses a hit, so hardwiring the flag to ``True`` in
    ``note_strikes`` left all 125 tests green while the overlay drew every strike
    as a landing. This overlay is the single most informative one, and hit and miss
    have to be visibly different; without that, a viewer cannot tell aiming from
    spraying, which is the question it exists to answer.
    """
    state = ViewerState()
    state.note_strikes({2: False, 5: True})
    assert state.flashes == {2: (False, FLASH_FRAMES), 5: (True, FLASH_FRAMES)}
    state.age_flashes()
    assert state.flashes == {2: (False, FLASH_FRAMES - 1), 5: (True, FLASH_FRAMES - 1)}
    # A later strike on the same predator replaces the flag, not just the clock.
    state.note_strikes({2: True})
    assert state.flashes[2] == (True, FLASH_FRAMES)


def test_resetting_trigger_stats_zeroes_every_counter() -> None:
    """reset() actually zeroes all four counters, in place.

    Nothing asserted this, so ``TriggerStats.reset`` could be ``pass`` with 125
    tests green -- and the per-episode trigger table, which is a deliverable,
    would silently become the running total from episode 2 onward. In place
    because ``Viewer`` holds the arrays and indexes into them per step; rebinding
    them would leave it writing into the old ones.
    """
    stats = TriggerStats.empty(2)
    counters = (stats.live_steps, stats.trigger_steps, stats.attempts, stats.hits)
    for counter in counters:
        counter[:] = [7, 3]
    stats.reset()
    for counter in counters:
        assert counter.tolist() == [0, 0]
    assert stats.live_steps.tolist() == [0, 0]
    assert stats.trigger_steps.tolist() == [0, 0]
    assert stats.attempts.tolist() == [0, 0]
    assert stats.hits.tolist() == [0, 0]
    assert stats.duty_cycle.tolist() == [0.0, 0.0]
    assert stats.hit_rate.tolist() == [0.0, 0.0]


def test_strike_flashes_expire() -> None:
    """A flash lasts exactly FLASH_FRAMES frames and then stops being drawn.

    Counted out step by step rather than by looping until the dict empties: a
    flash that never expired would hang that loop instead of failing it.
    """
    state = ViewerState()
    state.note_strikes({3: True})
    assert state.flashes == {3: (True, FLASH_FRAMES)}
    for remaining in range(FLASH_FRAMES - 1, 0, -1):
        state.age_flashes()
        assert state.flashes == {3: (True, remaining)}
    state.age_flashes()
    assert state.flashes == {}


def test_resetting_an_episode_clears_counters_and_trails() -> None:
    """Nothing from the previous episode survives into the next one's HUD."""
    state = ViewerState(trails=TrailBuffer(num_agents=2, capacity=4))
    state.captures, state.grazes, state.evasions = 5, 4, 3
    state.selected_reward = -9.0
    state.note_strikes({0: False})
    state.trails.record(np.zeros((2, 2), dtype=np.float32), np.ones(2, dtype=bool))
    state.reset_episode()
    assert (state.captures, state.grazes, state.evasions) == (0, 0, 0)
    assert state.selected_reward == 0.0
    assert state.flashes == {}
    assert len(state.trails) == 0


def test_trigger_rates_are_zero_rather_than_nan_before_anything_happens() -> None:
    """An untouched predator reports 0%, not a NaN the HUD would print as 'nan%'."""
    stats = TriggerStats.empty(3)
    assert stats.duty_cycle.tolist() == [0.0, 0.0, 0.0]
    assert stats.hit_rate.tolist() == [0.0, 0.0, 0.0]
    stats.live_steps[0] = 100
    stats.trigger_steps[0] = 25
    stats.attempts[0] = 8
    stats.hits[0] = 2
    assert stats.duty_cycle[0] == pytest.approx(0.25)
    assert stats.hit_rate[0] == pytest.approx(0.25)


def test_every_agent_in_the_default_roster_gets_a_distinct_label() -> None:
    """Twelve agents, twelve labels. Ambiguous labels are a miscount waiting to happen.

    Nine Prey were once counted in an eight-Prey arena off the unlabelled view;
    distinct per-agent labels are the fix, so collisions here would undo it.
    """
    env = ApexMatrixEnv()
    labels = [short_id(agent_id) for agent_id in env.possible_agents]
    assert len(set(labels)) == len(labels) == 12
    assert labels[:4] == ["p0", "p1", "p2", "p3"]
    assert labels[4:] == ["y0", "y1", "y2", "y3", "y4", "y5", "y6", "y7"]


def test_predator_and_prey_labels_cannot_be_confused() -> None:
    """Prey take 'y', not a second 'p'. Team is readable from the label alone."""
    assert short_id(f"{PREDATOR}_0").startswith("p")
    assert short_id(f"{PREY}_0").startswith("y")
    assert short_id(f"{PREDATOR}_0") != short_id(f"{PREY}_0")


def test_the_saved_checkpoint_round_trips_the_whole_config(trained_run: Path) -> None:
    """Everything needed to rebuild the run is in the checkpoint, not just weights."""
    payload = torch.load(
        trained_run / CHECKPOINT_NAME, map_location="cpu", weights_only=True
    )
    assert payload["config"]["env"] == asdict(resolve_env_config(trained_run))
    assert payload["config"]["ppo"] == asdict(resolve_ppo_config(trained_run))
    assert set(payload["teams"]) == {PREDATOR, PREY}


# --- Overlay robustness -----------------------------------------------------
#
# Smoke tests only: they assert that a frame comes back, never anything about
# what is in it. The gate requires that no overlay crashes on a degenerate world,
# and the degenerate worlds are the interesting ones -- an extinct team and a
# selected agent that has died are both routine late in an episode.


def _overlaid_env(**kwargs: int) -> tuple[ApexMatrixEnv, ViewerState]:
    """Return an offscreen env with every overlay switched on and trails recorded."""
    # The HUD tests run at 32+64 and 48+96 as well as the 12-agent default, per the
    # production-scale rule, and no team above 8 fits Milestone 8's identity one-hot. An
    # arena that cannot carry the channel declares that it does not, rather than being
    # handed a block that cannot say which animal each agent is. Nothing the renderer
    # reads is in that block, and the observation width is unchanged either way.
    crowded = max(kwargs.get("num_predators", 4), kwargs.get("num_prey", 8)) > 8
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        identity=IdentityConfig(visible=not crowded),
        **kwargs,
    )
    env.reset(seed=SEED)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    state.selected = env.possible_agents[0]
    env.render_overlays = state
    state.trails.record(env.world.positions, env.world.alive)
    return env, state


def test_every_overlay_draws_a_frame() -> None:
    """All five overlays on, and each one alone, produce a frame."""
    env, state = _overlaid_env()
    try:
        assert env.render() is not None
        for name in OVERLAY_ORDER:
            state.overlays = dict.fromkeys(OVERLAY_ORDER, False)
            state.overlays[name] = True
            assert env.render() is not None
        state.overlays = dict.fromkeys(OVERLAY_ORDER, False)
        assert env.render() is not None
    finally:
        env.close()


def test_overlays_survive_an_extinct_prey_population() -> None:
    """Targeting and arcs draw nothing rather than indexing an empty team."""
    env, state = _overlaid_env()
    try:
        world = env.world
        world.alive[world.team_rows(PREY, alive_only=False)] = False
        state.note_strikes({0: True})
        assert env.render() is not None
        world.alive[:] = False
        assert env.render() is not None
    finally:
        env.close()


def test_overlays_survive_the_selected_agent_dying() -> None:
    """Sensor rays are skipped for a corpse, for no selection, and for a stranger.

    ``_draw_sensor_rays`` guards on ``row is None or not alive[row]``. The dead
    branch was covered and the ``row is None`` branch was not -- the docstring
    named a guard the test never reached, because ``selected = None`` returns one
    line earlier. A selection naming an agent outside the roster is what reaches
    it, and the HUD must still label the selection rather than index nothing.
    """
    env, state = _overlaid_env()
    try:
        world = env.world
        state.selected = "prey_0"
        world.alive[world.agent_index["prey_0"]] = False
        assert env.render() is not None
        assert env._hud_lines(world)[2].startswith("sel  y0")

        # Not in the roster at all: reaches the row-is-None guard.
        state.selected = "prey_99"
        assert "prey_99" not in world.agent_index
        assert env.render() is not None
        assert env._hud_lines(world)[2].startswith("sel y99")

        state.selected = None
        assert env.render() is not None
        assert env._hud_lines(world)[2].startswith("sel  --")
    finally:
        env.close()


def test_a_zero_food_arena_renders() -> None:
    """The food HUD ratio does not divide by an empty node array."""
    env, _ = _overlaid_env(num_food=0, num_obstacles=0)
    try:
        assert env.render() is not None
    finally:
        env.close()


# --- The HUD's strings ------------------------------------------------------
#
# Still nothing here asserts about pixels in a frame. It asserts the *strings*
# _draw_hud will draw, and the width those strings render to -- which is a
# measurement of text, not an inspection of a rendered image. Three findings live
# in this section: the per-team death count, the width of the counts line, and the
# provenance label.


def _rendered(**kwargs: int) -> tuple[ApexMatrixEnv, ViewerState]:
    """Return an overlaid env that has rendered once, so the fonts exist."""
    env, state = _overlaid_env(**kwargs)
    state.captures, state.grazes, state.evasions = 5, 12, 103
    env.render()
    return env, state


def _assert_lines_fit(env: ApexMatrixEnv) -> None:
    """Assert every line the HUD draws renders inside the window, in its own font."""
    for line in env._hud_lines(env.world):
        width = env._hud_font.size(line)[0]
        assert width <= HUD_TEXT_PX, f"{width}px > {HUD_TEXT_PX}px: {line!r}"
    for line in env._legend_lines():
        width = env._legend_font.size(line)[0]
        assert width <= HUD_TEXT_PX, f"{width}px > {HUD_TEXT_PX}px: {line!r}"


def test_the_hud_counts_deaths_per_team_as_agents_die() -> None:
    """Live and dead are both reported per team, and both track the world.

    Asserted *under* the state change, not at reset. At reset every death count is
    zero, so a HUD that read ``team_rows`` with the ``alive_only`` default -- which
    drops the dead rows from the denominator as well -- still prints something
    plausible: ``PRED 27/27 (0 dead)``. That swap left all 125 tests green and
    made deaths read 0 forever, which is the miscount the death column exists
    to prevent.

    Measured at 32+64, not at the 12-agent default, per the production-scale rule.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        num_predators=32,
        num_prey=64,
        identity=IdentityConfig(visible=False),
    )
    env.reset(seed=SEED)
    try:
        env.render()
        world = env.world
        assert (
            env._hud_lines(world)[0]
            == "step    0/1000  PRED 32/32 (0 dead)  PREY 64/64 (0 dead)"
        )
        world.alive[world.team_rows(PREDATOR, alive_only=False)[:5]] = False
        world.alive[world.team_rows(PREY, alive_only=False)[:9]] = False
        assert (
            env._hud_lines(world)[0]
            == "step    0/1000  PRED 27/32 (5 dead)  PREY 55/64 (9 dead)"
        )
        world.alive[:] = False
        assert (
            env._hud_lines(world)[0]
            == "step    0/1000  PRED 0/32 (32 dead)  PREY 0/64 (64 dead)"
        )
        _assert_lines_fit(env)
    finally:
        env.close()


def test_the_hud_reports_food_and_the_episode_event_counts() -> None:
    """Food and the capture/graze/evasion counters reach the panel verbatim."""
    env, state = _rendered()
    try:
        assert env._hud_lines(env.world)[1] == (
            "food 12/12  captures  5  grazes 12  evasions 103"
        )
        env.world.food_active[:4] = False
        state.captures, state.grazes, state.evasions = 0, 1, 22
        assert env._hud_lines(env.world)[1] == (
            "food 8/12  captures  0  grazes  1  evasions  22"
        )
    finally:
        env.close()


def test_the_hud_reports_the_selection_the_rate_and_the_pause_state() -> None:
    """The third line names the selected agent, its reward, the rate and PAUSED."""
    env, state = _rendered()
    try:
        state.selected_reward = -1.25
        state.fps = 5.0
        assert env._hud_lines(env.world)[2] == "sel  p0  reward  -1.250  5 fps"
        state.paused = True
        assert env._hud_lines(env.world)[2] == "sel  p0  reward  -1.250  5 fps  PAUSED"
    finally:
        env.close()


def test_the_plain_debug_window_still_gets_counts_and_food() -> None:
    """With no view state the panel keeps the two lines that describe the world.

    ``run_debug_window`` attaches no overlays, so the overlay-only lines are
    absent -- but the counts and the food ratio are world state, not view state,
    and must not disappear with them.

    **The biological-time line is world state too** -- ``world.step`` and the
    run's own metabolism block -- so it is here as well, and the count is three
    rather than two. Written as an exact length and an exact string per line, not as
    a membership test: a line that vanished from the plain window while surviving in
    the overlaid one is exactly the defect this test caught for the food ratio.
    """
    env = ApexMatrixEnv(render_mode="rgb_array")
    env.reset(seed=SEED)
    try:
        env.render()
        lines = env._hud_lines(env.world)
        assert len(lines) == 3
        assert lines[0].startswith("step")
        assert lines[1] == "food 12/12"
        assert lines[2].startswith("bio ")
        assert BIO_ANCHOR_NAME in lines[2]
        assert env._legend_lines() == []
        _assert_lines_fit(env)
    finally:
        env.close()


@pytest.mark.parametrize(
    "roster",
    [{}, {"num_predators": 32, "num_prey": 64}, {"num_predators": 48, "num_prey": 96}],
)
def test_every_hud_line_renders_inside_the_window(roster: dict[str, int]) -> None:
    """No line the HUD draws overruns the 710px available, at any tested roster.

    The counts line used to be a single 73-character string that overran by 166px
    at the *default* 12-agent roster -- the food ratio and part of the Prey death
    count were off the right edge of every frame ever produced -- and it grew to
    924px at 96 agents. Nothing measured it, because the only assertions about the
    HUD were that a frame came back.

    Widest at maximum deaths, since two-digit death counts are wider than the
    one-digit ones a freshly reset arena reports.
    """
    env, _ = _rendered(**roster)
    try:
        _assert_lines_fit(env)
        env.world.alive[:] = False
        env.world.food_active[:] = False
        _assert_lines_fit(env)
    finally:
        env.close()


# --- The provenance label ---------------------------------------------------


def _label_for(
    tmp_path: Path, trained_run: Path, experiment: str, deterministic: bool
) -> str:
    """Return the on-screen label for a run named ``experiment/seed0``.

    Built by ``scripts.watch._policy_label`` from a real checkpoint rather than
    hand-written, because the label's length -- the whole defect -- comes from the
    run directory name that function reads.
    """
    run = tmp_path / experiment / "seed0"
    run.mkdir(parents=True, exist_ok=True)
    (run / CHECKPOINT_NAME).write_bytes((trained_run / CHECKPOINT_NAME).read_bytes())
    return _policy_label(run, deterministic)


def test_the_provenance_label_renders_whole_for_every_configured_experiment(
    trained_run: Path, tmp_path: Path
) -> None:
    """Every experiment in configs/, in both modes, renders without being cut.

    The defect: the label was appended to a large-font counts line and overran the
    710px available by 466 to 574px, so four of five realistic labels lost their
    tail -- including the ``--stochastic`` command published to the Lead
    Developer, and including one that rendered ``prey:TRAINED`` as
    ``prey:TRAINE``. ``scripts/watch.py:20`` states that random behaviour must
    never be mistaken for trained behaviour, and this label is the on-screen half
    of that guarantee.

    It survived review because the scratch frame-dumper substituted a
    14-character label, so the tool that existed to expose the defect concealed
    it. Derived from ``configs/`` rather than from a hand-copied list so that a
    longer experiment name added later fails here on the day it lands.
    """
    experiments = sorted(path.stem for path in Path("configs").glob("*.yaml"))
    assert experiments, "no configs to derive run names from"
    # Run names that exist under runs/ without a config of their own, because
    # they were produced with --experiment rather than by a YAML file.
    experiments += ["exp1_viewer_checkpointed", "default_selfplay", "m3a_balance"]
    # Milestone 3d's sweep arms. Their configs are generated next to the runs
    # rather than authored under configs/, so the glob above cannot see them.
    experiments += [f"m3d_cost_c{tag}" for tag in ("000", "090", "200", "400")]

    env, state = _rendered()
    try:
        for experiment in experiments:
            for deterministic in (True, False):
                label = _label_for(tmp_path, trained_run, experiment, deterministic)
                state.policy_label = label
                rendered = env._legend_lines()[0]
                assert rendered == label, f"shortened: {rendered!r}"
                assert LABEL_ELLIPSIS not in rendered
                assert f"{PREDATOR[:4]}:" in rendered
                assert f"{PREY[:4]}:" in rendered
                assert ("det" if deterministic else "sampled") in rendered
                assert experiment in rendered
                _assert_lines_fit(env)
    finally:
        env.close()


def test_the_random_baseline_label_renders_whole() -> None:
    """The --random label is the one that must never be confused with a trained run."""
    env, state = _rendered()
    try:
        state.policy_label = "RANDOM baseline"
        assert env._legend_lines()[0] == "RANDOM baseline"
        _assert_lines_fit(env)
    finally:
        env.close()


def test_a_label_too_long_to_fit_is_marked_as_shortened(trained_run: Path) -> None:
    """An unbounded run name loses its path, keeps its claim, and says it was cut.

    Truncation is not itself the defect: a run directory name is unbounded, so no
    layout fits every one. Truncation that cannot be *seen* is the defect --
    ``prey:TRAINE`` reads as a word rather than as a fragment. So the label is
    built claim-first (``scripts.watch._policy_label``) and the marker is
    mandatory: what gets dropped is the path, which stdout prints in full.
    """
    env, state = _rendered()
    try:
        claim = "pred:TRAINED prey:frozen sampled"
        state.policy_label = f"{claim}  a_very_long_experiment_name{'z' * 400}/seed0"
        rendered = env._legend_lines()[0]
        assert rendered.startswith(claim), rendered
        assert rendered.endswith(LABEL_ELLIPSIS)
        assert len(rendered) < len(state.policy_label)
        _assert_lines_fit(env)
    finally:
        env.close()


def test_the_label_puts_the_trained_claim_ahead_of_the_run_path(
    trained_run: Path, tmp_path: Path
) -> None:
    """Field order is what makes the droppable part the path, not the claim.

    ``fit_text`` shortens from the right. With the run path first -- as the label
    was built -- the characters at risk were ``prey:TRAINED`` and the acting mode,
    which is the one thing on the panel that must not be wrong.
    """
    label = _label_for(tmp_path, trained_run, "exp1_predators_vs_frozen_prey", False)
    assert label.startswith(f"{PREDATOR[:4]}:")
    assert label.index(f"{PREY[:4]}:") < label.index("exp1_predators_vs_frozen_prey")
    assert label.index("sampled") < label.index("exp1_predators_vs_frozen_prey")
    assert label.endswith("exp1_predators_vs_frozen_prey/seed0")


# --- Frame shape and drawn geometry -----------------------------------------


def test_the_rendered_frame_is_the_arena_plus_the_hud_strip() -> None:
    """render() returns (WINDOW_PX + HUD_PX, WINDOW_PX, 3): a public return value.

    Nothing pinned the height, so setting ``HUD_PX = 0`` passed all 125 tests --
    the entire count panel could vanish and only a human looking at a window would
    have noticed.

    Pinning the shape against the constants alone would be the same tautology
    again, since ``HUD_PX = 0`` satisfies it. So the panel is also required to be
    tall enough for the lines ``_draw_hud`` places in it, and the large lines are
    required not to run into the small ones.
    """
    env, _ = _rendered()
    try:
        frame = env.render()
        assert frame.shape == (WINDOW_PX + HUD_PX, WINDOW_PX, 3)
        assert frame.dtype == np.uint8

        hud_lines = env._hud_lines(env.world)
        legend_lines = env._legend_lines()
        # Four large lines since biological time was added, which is why HUD_PX
        # went to 172 and LEGEND_TOP_PX to 114: a fourth line in the old 150px strip
        # started at y = 86 and the legend was painted over it at 92.
        assert len(hud_lines) == 4
        assert len(legend_lines) == 3
        used = HUD_LINE_TOP_PX + len(hud_lines) * HUD_LINE_STEP_PX
        assert used <= LEGEND_TOP_PX, f"{used}px of large lines runs into the legend"
        used = LEGEND_TOP_PX + len(legend_lines) * LEGEND_STEP_PX
        assert used <= HUD_PX, f"the panel draws {used}px into a {HUD_PX}px strip"
    finally:
        env.close()


def test_a_body_on_a_wall_is_drawn_whole_inside_the_arena() -> None:
    """A drawn centre is nudged inward by its radius, so no disc is clipped.

    Measured over one trained episode, 1655 draw events: 17.0% of bodies were
    clipped by an arena edge. On the bottom wall the clipped part is then painted
    over by the HUD panel, which ``render`` fills after the agents -- in one frame
    dump the HUD read ``PRED 4/4`` and p1 could not be found in the arena.
    Predators sit in the 3 m wall band 42.3% of the time, so this is the
    common case, and a body the viewer cannot see is a body it cannot count: the
    same miscount the death column exists to prevent.
    """
    corners = (
        (0, 0),
        (WINDOW_PX, WINDOW_PX),
        (0, WINDOW_PX),
        (WINDOW_PX, 0),
        (WINDOW_PX // 2, WINDOW_PX),
        (WINDOW_PX, WINDOW_PX // 2),
    )
    for radius in (5, 9, 16, 24):
        for centre in corners:
            x, y = clamp_drawn_centre(centre, radius)
            assert radius <= x <= WINDOW_PX - radius, f"{centre} r{radius} -> {(x, y)}"
            assert radius <= y <= WINDOW_PX - radius, f"{centre} r{radius} -> {(x, y)}"
    # An agent clear of every wall is drawn exactly where it is.
    assert clamp_drawn_centre((300, 400), 24) == (300, 400)


# --- What the renderer actually drew, at the walls --------------------------
#
# The two tests below used to recompute ``clamp_drawn_centre`` inside the test and
# assert about their own arithmetic; their only contact with the
# renderer was ``assert env.render() is not None``, which cannot fail. Replacing the
# clamp call in ``_draw_agents`` with the raw ``_to_pixels`` left all 76 viewer tests
# green. Everything here therefore counts pixels in a frame the renderer produced and
# compares them against the same agent in the middle of the arena.


def _arena_pixels(frame: np.ndarray, color: tuple[int, int, int]) -> int:
    """Count pixels of exactly ``color`` in the ARENA, never in the HUD strip.

    ``_draw_hud`` paints the panel separator in :data:`COLOR_OBSTACLE` across the
    full window width, so a whole-frame count of that colour has a floor of
    720 and can never reach zero -- deleting the obstacle sight rim outright left the
    count assertion passing. Every pixel claim in this file is about the arena, so the
    slice belongs here rather than at each call site.
    """
    arena = frame[:WINDOW_PX]
    return int(np.count_nonzero(np.all(arena == np.array(color, np.uint8), axis=-1)))


def _solo_env(bars: bool = False) -> tuple[ApexMatrixEnv, ViewerState]:
    """Return an arena holding one drawable subject, with every overlay switched off.

    View state is attached but every overlay is ``False``, so no trail, targeting
    line, strike arc or sensor ray can land in a count -- while ``selected`` is still
    honoured, which is the only way to get the selection ring under test. Terrain is
    removed so the frame holds nothing but the one body.

    **Except ``bars``, which is switchable, and that switch is the whole point.**
    With every overlay off this sweep could not see the bar stack, so the third
    instance of the clip -- ``_draw_bars`` reaching 21px above a body the clamp
    protected to 14 -- sat right under the test written to catch exactly that, for
    a whole round. A predator at the top wall drew **no
    stamina bar and no exhaustion tick at all**.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        num_obstacles=0,
        num_food=0,
        reproduction=BREEDING,
        identity=IdentityConfig(visible=False),
    )
    env.reset(seed=SEED)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    state.overlays = dict.fromkeys(OVERLAY_ORDER, False)
    state.overlays["bars"] = bars
    env.render_overlays = state
    env.world.alive[:] = False
    return env, state


def _wound_and_quicken(env: ApexMatrixEnv, row: int) -> None:
    """Leave ``row`` the only living agent, wounded and part-way through a gestation.

    Every optional mark is switched on at once -- the wound arc, the closed gestation
    ring and the progress arc -- so one sweep of positions covers all of them. A test
    that parked a healthy, barren subject at a wall would report the body clipped and
    say nothing at all about the rings, which is exactly the defect.
    """
    world = env.world
    world.alive[:] = False
    world.alive[row] = True
    world.sex[row] = SEX_FEMALE
    world.health[row] = 55.0
    world.pregnant[row] = True
    world.gestation[row] = 20
    # Part-filled bars, so COLOR_BAR_BG is visible behind them rather than painted
    # over, and a non-zero cooldown so a Predator's third bar is drawn at all. A
    # full bar hides its own background and a zero cooldown draws no cooldown pixels,
    # either of which would leave a bar colour absent from the sweep and therefore
    # equal at every position for the wrong reason.
    world.stamina[row] = MAX_STAMINA * 0.6
    world.energy[row] = MAX_ENERGY * 0.5
    world.cooldown[row] = max(STRIKE_COOLDOWN_STEPS // 2, 1)


def _marks_on_the_body(
    env: ApexMatrixEnv, row: int, position: tuple[float, float], orientation: float
) -> dict[str, int]:
    """Move the subject, render, and count every mark the renderer drew on it.

    One dictionary per position so a comparison against the arena-centre reading names
    which mark was clipped rather than only that something was. Every colour here is
    unique to one mark within the arena.
    """
    world = env.world
    world.positions[row] = position
    world.orientations[row] = orientation
    frame = env.render()
    body = COLOR_PREDATOR if bool(world.is_predator[row]) else COLOR_PREY
    marks = {
        "body": _arena_pixels(frame, body),
        "health": _arena_pixels(frame, COLOR_HEALTH),
        "wound": _arena_pixels(frame, COLOR_WOUND),
        "carrying": _arena_pixels(frame, COLOR_PREGNANT_DIM),
        "gestation": _arena_pixels(frame, COLOR_PREGNANT),
        "selection": _arena_pixels(frame, COLOR_SELECTED),
        "nose": _arena_pixels(frame, COLOR_HUD),
    }
    if env._overlay_enabled("bars"):
        marks["bar_bg"] = _arena_pixels(frame, COLOR_BAR_BG)
        marks["stamina"] = _arena_pixels(frame, COLOR_STAMINA)
        marks["energy"] = _arena_pixels(frame, COLOR_ENERGY)
        marks["tick"] = _arena_pixels(frame, COLOR_EXHAUSTION_TICK)
        if bool(world.is_predator[row]):
            marks["cooldown"] = _arena_pixels(frame, COLOR_COOLDOWN)
    return marks


# The bright gestation arc is drawn over the dim "she is carrying" circle, and where
# their boundary pixel lands depends on the integer centre the body was clamped to.
# **Measured over both teams, four walls, four corners and eight headings -- 128
# placements** -- with the clamp correct: body, health ring, wound arc, selection ring
# and nose line are EXACT at every one of them, and only these two colours move, by at
# most 4px individually and 2px in their sum. Re-measured at the close-up scale, where
# the ring is 1,174px rather than 255px and the noise could have scaled with the
# circumference: the worst case over five gestation values and eight placements is
# still 2px, 0.17% of the ring. Against that, the clip this sweep exists to catch
# removed 48 to 125px at the small scale and would remove hundreds at the large one.
# So the two are compared with a measured allowance and everything else with exact
# equality; the allowance is not a tolerance that was widened until the test passed,
# it is the rasterisation noise floor, and it was measured at both scales.
#
# **The bound, so that whoever needs it finds the number instead of the failure**
# (recorded rather than chased). The 4px individual figure holds at the default
# scale, which is the only scale the sweeps below run at. At the CLOSE-UP
# scale -- drawn radius 54 rather than 5 to 9 -- the individual ``gestation``
# deviation reaches **5**, one past this constant, swept over gestation 1 to 39 at
# eight placements. **The sum constraint does not move**: it is still 2 there, which
# is why the pair is guarded by the sum as well as individually, and the sum is the
# constraint that actually holds across scales. A close-up ring sweep therefore needs
# ``RING_RASTER_SLACK_PX = 5``, not a re-measurement.
#
# Neither constant can mask the defect they exist beside: body, health, wound,
# selection and nose are compared EXACTLY, so restoring the clip is caught on those
# four marks whatever these two are set to.
RING_RASTER_SLACK_PX = 4
RING_INK_SLACK_PX = 2
# The two the allowance applies to. Everything else _marks_on_the_body reports is
# compared exactly, and the set is derived from the reading rather than listed, so a
# mark added to that dictionary is guarded the moment it appears.
SLACK_MARKS = ("carrying", "gestation")


def _assert_marks_match(
    here: dict[str, int], centre: dict[str, int], where: object
) -> None:
    """Assert every mark drawn at ``where`` matches the same body in the open."""
    assert set(here) == set(centre), set(here) ^ set(centre)
    for mark in sorted(set(here) - set(SLACK_MARKS)):
        assert here[mark] == centre[mark], (
            f"{mark}: {here[mark]}px at {where} against {centre[mark]}px in the open. "
            f"The difference is what the wall clipped off. Full reading {here} "
            f"against {centre}."
        )
    for mark in SLACK_MARKS:
        assert abs(here[mark] - centre[mark]) <= RING_RASTER_SLACK_PX, (
            f"{mark}: {here[mark]}px at {where} against {centre[mark]}px in the open, "
            f"past the {RING_RASTER_SLACK_PX}px rasterisation floor. Full reading "
            f"{here} against {centre}."
        )
    ink = here["carrying"] + here["gestation"]
    reference = centre["carrying"] + centre["gestation"]
    assert abs(ink - reference) <= RING_INK_SLACK_PX, (
        f"the whole gestation ring is {ink}px at {where} against {reference}px in "
        "the open: the arc and the circle it sits on cannot both have moved"
    )


def _assert_frame_edge_is_clear(frame: np.ndarray, where: object) -> None:
    """Assert the outermost ring of arena pixels holds nothing that was drawn on a body.

    A mark touching the frame edge is a mark that was about to be cut off, and on the
    bottom edge it is one ``_draw_hud`` then paints over. The clamp leaves
    :data:`BODY_OUTER_GAP_PX` of clear air outside the outermost ring precisely so this
    is checkable as an absolute rather than as a tolerance.
    """
    arena = frame[:WINDOW_PX]
    border = np.concatenate([arena[0], arena[-1], arena[:, 0], arena[:, -1]]).reshape(
        -1, 3
    )
    for name, color in (
        ("predator body", COLOR_PREDATOR),
        ("prey body", COLOR_PREY),
        ("health ring", COLOR_HEALTH),
        ("wound arc", COLOR_WOUND),
        ("gestation ring", COLOR_PREGNANT_DIM),
        ("gestation arc", COLOR_PREGNANT),
        ("selection ring", COLOR_SELECTED),
        ("nose line", COLOR_HUD),
        # The omission of these five was worth more than the defect they were
        # omitted for: the bar stack is the one mark on a body that is not
        # a ring, and leaving it off this list is why the sweep that found the label
        # instance of the clip walked past the bar instance.
        ("bar background", COLOR_BAR_BG),
        ("stamina bar", COLOR_STAMINA),
        ("energy bar", COLOR_ENERGY),
        ("cooldown bar", COLOR_COOLDOWN),
        ("exhaustion tick", COLOR_EXHAUSTION_TICK),
    ):
        touching = int(
            np.count_nonzero(np.all(border == np.array(color, np.uint8), axis=-1))
        )
        assert touching == 0, f"{touching}px of {name} on the frame edge at {where}"


def test_the_label_clears_every_mark_drawn_on_the_body() -> None:
    """The agent label sits outside the outermost ring, at every position.

    **This closes a gap a sabotage run found in this file's own guard.** The label is
    blitted last and carries an opaque ``COLOR_LABEL_BG``, so at ``radius + 2`` it sat
    on top of all three rings; that was found by noticing the counts *moved*
    between the arena centre and the right wall, where ``label_origin`` flips the label
    inboard. Raising ``BODY_OUTER_GAP_PX`` to 22 for the bar stack stopped the flip
    happening at all for a two-character label -- so the wall sweep went quiet, and
    reverting the label offset to the bare ``radius`` became invisible to it: the label
    covered the rings **equally at every position**, and a comparison between positions
    cannot see a constant.

    So this asserts the geometry directly, and reads every term off the frame rather
    than recomputing the clamp. The selection ring is a circle of known colour: its
    pixels give the drawn centre and its own radius. No pixel of the label's black
    backing may fall inside that radius.
    """
    env, state = _solo_env()
    try:
        row = env.world.agent_index["prey_3"]
        state.selected = "prey_3"
        _wound_and_quicken(env, row)
        edge = float(env.arena_size)
        middle = edge / 2.0
        for place in ((middle, middle), (edge, middle), (0.0, middle), (edge, edge)):
            env.world.positions[row] = place
            frame = env.render()[:WINDOW_PX]
            ring = np.argwhere(
                np.all(frame == np.array(COLOR_SELECTED, np.uint8), axis=-1)
            )
            assert ring.size, place
            centre = ring.mean(axis=0)
            ring_radius = np.hypot(*(ring - centre).T).max()
            backing = np.argwhere(
                np.all(frame == np.array(COLOR_LABEL_BG, np.uint8), axis=-1)
            )
            assert backing.size, "no label was drawn, so this proves nothing"
            nearest = np.hypot(*(backing - centre).T).min()
            assert nearest > ring_radius, (
                f"at {place} the label's backing comes within {nearest:.1f}px of the "
                f"body centre while the outermost ring reaches {ring_radius:.1f}px, "
                "so the label is painted over a mark that carries state"
            )
    finally:
        env.close()


def test_a_predator_in_the_corner_clears_the_hud_panel_and_the_frame() -> None:
    """A cornered predator draws the same number of pixels as one in the open.

    **Rewritten, because the version it replaces was hollow.** It
    recomputed ``clamp_drawn_centre`` inside the test and asserted about its own
    arithmetic. Replacing the clamp call in ``_draw_agents`` with the raw
    ``_to_pixels`` left all 76 viewer tests green -- that defect live and unguarded,
    in one of the two tests that exist to prevent it. ``predator_1`` at world
    ``(0, 0)`` gives a raw centre of ``(0, 720)``: half the body off-frame and 9px
    into the HUD strip.

    So the assertion is a **pixel count off the rendered frame**, compared against the
    same agent at the arena centre at the same heading. A whole body is a whole body:
    clip any of it and the count falls. Nothing here recomputes what the renderer
    computed. The heading sweep is kept and applied to the frame.
    """
    env, state = _solo_env()
    try:
        row = env.world.agent_index["predator_1"]
        state.selected = "predator_1"
        _wound_and_quicken(env, row)
        edge = float(env.arena_size)
        for eighth in range(8):
            orientation = eighth * math.pi / 4.0
            centre = _marks_on_the_body(env, row, (edge / 2.0, edge / 2.0), orientation)
            assert centre["body"] > 0 and centre["health"] > 0
            for corner in ((0.0, 0.0), (edge, edge), (0.0, edge), (edge, 0.0)):
                here = _marks_on_the_body(env, row, corner, orientation)
                _assert_marks_match(here, centre, (corner, orientation))
                _assert_frame_edge_is_clear(env.render(), corner)
    finally:
        env.close()


def test_a_label_at_the_right_wall_flips_to_the_inboard_side() -> None:
    """Labels stay inside the arena: 10.6% of them used to run off the right edge.

    An unreadable label is an uncountable agent, which is the finding the labels
    were added for in the first place.
    """
    size = (16, 14)
    # Clear of the walls: to the right of the body, vertically centred on it.
    assert label_origin((300, 300), 9, size) == (311, 293)
    # Right wall: flipped to the left of the body rather than off the frame.
    x, y = label_origin((WINDOW_PX - 2, 300), 9, size)
    assert x + size[0] <= WINDOW_PX
    assert x >= 0
    assert x < WINDOW_PX - 2, "label was not flipped inboard"
    # Top and bottom walls: never above the frame, never into the HUD strip.
    assert label_origin((300, 0), 9, size)[1] == 0
    assert label_origin((300, WINDOW_PX), 9, size)[1] == WINDOW_PX - size[1]
    # Left wall: still inside, since the flip must not overshoot the other way.
    x, _ = label_origin((0, 300), 9, size)
    assert 0 <= x and x + size[0] <= WINDOW_PX


def test_every_agent_parked_on_a_wall_still_draws_a_whole_body() -> None:
    """Both silhouettes, every wall and corner, every mark: nothing is clipped.

    **Rewritten** for the reason given on the corner test above: the
    version this replaces recomputed the clamped centre and survived deleting the
    clamp entirely.

    Both teams, so both silhouettes and both drawn radii are covered; the four walls
    and the four corners; eight headings each; and **every mark on the body** -- the
    polygon, the health ring, the wound arc, the closed gestation ring, the gestation
    progress arc, the selection ring and the nose line -- counted off the rendered
    frame and required to equal the count for the same agent, at the same heading, in
    the middle of the arena.

    That last part is what makes this catch the ring clip as well as the body one:
    the body went through ``clamp_drawn_centre`` and the rings did not, so a ring was
    clipped at a wall while the polygon was whole.

    **Run twice per team, with the bar overlay off and on.** With it off
    this sweep cannot see ``_draw_bars``, which is the only mark on a body that is not
    a ring and which reached 21px above a body the clamp protected to 14 -- a predator
    at the top wall drew no stamina bar and no exhaustion tick at all, one round after
    this very test found the label instance of the same defect.
    """
    for agent_id, bars in (
        ("predator_2", False),
        ("prey_3", False),
        ("predator_2", True),
        ("prey_3", True),
    ):
        env, state = _solo_env(bars=bars)
        try:
            row = env.world.agent_index[agent_id]
            state.selected = agent_id
            _wound_and_quicken(env, row)
            edge = float(env.arena_size)
            middle = edge / 2.0
            places = (
                (0.0, middle),
                (edge, middle),
                (middle, 0.0),
                (middle, edge),
                (0.0, 0.0),
                (edge, 0.0),
                (0.0, edge),
                (edge, edge),
            )
            for eighth in range(8):
                orientation = eighth * math.pi / 4.0
                centre = _marks_on_the_body(env, row, (middle, middle), orientation)
                # Every mark is present in the open, so a zero at a wall is a clip
                # rather than a mark that was never drawn in the first place.
                for mark, count in centre.items():
                    assert count > 0, (agent_id, bars, orientation, mark, centre)
                for place in places:
                    here = _marks_on_the_body(env, row, place, orientation)
                    _assert_marks_match(
                        here, centre, (agent_id, bars, place, orientation)
                    )
                    _assert_frame_edge_is_clear(env.render(), (agent_id, bars, place))
        finally:
            env.close()


# --- Controls ---------------------------------------------------------------


def test_every_overlay_has_a_number_key_and_the_next_key_toggles_nothing() -> None:
    """The overlay hotkeys are derived from OVERLAY_ORDER, not hardcoded as 1-5.

    ``pygame.K_1 <= key <= pygame.K_5`` was correct only for exactly the current
    five overlays: a sixth would have been unreachable from the keyboard, and
    removing one would have indexed past the end of ``OVERLAY_ORDER``. Neither
    failure is visible from reading the line.
    """
    import pygame

    from scripts.watch import Viewer

    env = ApexMatrixEnv()
    env.reset(seed=SEED)
    try:
        state = ViewerState()
        viewer = Viewer(
            env=env, policies=None, state=state, deterministic=True, seed=SEED
        )
        for position, name in enumerate(OVERLAY_ORDER):
            before = dict(state.overlays)
            assert viewer._handle_key(pygame.K_1 + position) is True
            assert state.overlays[name] is not before[name], name
            for other in OVERLAY_ORDER:
                if other != name:
                    assert state.overlays[other] == before[other]
        # One key past the last overlay must not wrap onto the first one.
        before = dict(state.overlays)
        assert viewer._handle_key(pygame.K_1 + len(OVERLAY_ORDER)) is True
        assert state.overlays == before
    finally:
        env.close()


# --- The frame tool's arena -------------------------------------------------
#
# ``scripts/viewer_frames.py`` built ``ApexMatrixEnv`` from four resolvers and
# omitted ``identity=`` and ``reproduction=``, so it rendered a 12-row arena with
# reproduction disabled while claiming to render a 24-row Milestone 9 run. **Nothing
# raised**: the observation width is 155 either way, so ``load_team_policies``'s width
# gate passed by coincidence, and ``resolve_roster_size`` reads the run config rather
# than the built env, so the roster mismatch was not caught either. The divergence
# between the run loaded and the arena drawn was silent, which is the one failure shape
# the width gate was built to stop arriving through the door it does not cover.


def test_the_frame_tool_builds_the_arena_it_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``viewer_frames.build_env`` reproduces the run's own roster, sex and identity.

    Asserted against the **resolvers**, never against a literal: a hard-coded 24 would
    agree with a build that happened to be right for this fixture and say nothing about
    the next run the tool is repointed at. Read from a committed fixture rather than
    from ``runs/``, so a clone runs this rather than skipping it -- the fixture arm is a
    Milestone 9 run, which is what makes it able to see the defect at all.

    Four independent consequences of the two omitted blocks, because roster size alone
    is satisfiable by accident on a run whose dormant slots happen to number zero:

    * the roster has the run's dormant slots in it (24 rows, not 12);
    * ``reproduction.enabled`` matches, so ``world.pregnant`` can ever be True;
    * every living row carries a sex, which is what mating is selected on;
    * ``identity.visible`` matches, so the policies are not fed a channel they never
      trained with.
    """
    from scripts import viewer_frames

    run = fixtures.arm("m9_stage_a")
    monkeypatch.setattr(viewer_frames, "RUN", str(run))
    expected_reproduction = resolve_reproduction_config(run)
    expected_identity = resolve_identity_config(run)
    expected_rows = resolve_roster_size(run)

    env = viewer_frames.build_env(str(run), render_mode=None)
    try:
        env.reset(seed=SEED)
        assert len(env.possible_agents) == expected_rows, (
            f"the tool built a {len(env.possible_agents)}-row arena for a run trained "
            f"over {expected_rows} rows; the dormant slots a birth activates are the "
            "difference, and nothing in the load path checks it"
        )
        assert env.reproduction == expected_reproduction
        assert env.reproduction.enabled is expected_reproduction.enabled
        assert env.identity == expected_identity
        assert env.identity.visible is expected_identity.visible
        world = env.world
        assert len(world.agent_ids) == expected_rows
        living = world.alive
        assert bool(np.any(living))
        assert not np.any(world.sex[living] == SEX_NONE), (
            "a living agent with no sex means the arena was built without the run's "
            "ReproductionConfig, so no mating predicate can ever select anyone"
        )
    finally:
        env.close()


def test_the_frame_tool_can_open_the_run_it_is_pointed_at() -> None:
    """``RUN`` names a directory whose weights this build accepts.

    The constant was ``runs/m3d_cost_c000/seed0`` for two milestones, a 120-wide
    checkpoint ``load_team_policies`` refuses outright -- so the tool that exists to
    expose viewer defects could not be opened at all. Only the resolvers are exercised
    here, not the 175 MB of untracked runs: what can be checked on any tree is that the
    path is spelled as a run directory and that the width the tool would load at is the
    width this build uses.
    """
    from scripts import viewer_frames

    run = Path(viewer_frames.RUN)
    assert run.parts[0] == "runs", viewer_frames.RUN
    assert run.name.startswith("seed"), viewer_frames.RUN
    if not (run / "checkpoint.pt").is_file():
        # A clone has no runs/. The spelling above is all that is checkable there;
        # on the machine that trained them the checkpoint is opened for real.
        return
    policies = load_team_policies(viewer_frames.RUN)
    assert set(policies) == {PREDATOR, PREY}
    assert resolve_reproduction_config(viewer_frames.RUN).enabled is True, (
        "the frame tool is pointed at a run with reproduction disabled, so the "
        "pregnancy indicator has nothing to draw"
    )


def test_two_demo_runs_at_the_same_seed_produce_identical_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The demo is reproducible: same seed, same PNG bytes.

    ``reset(seed=...)`` fixed the arena layout and nothing fixed the
    policy: under ``--stochastic`` the actions are sampled from torch's global
    generator, so two runs of the same command produced different episodes --
    measured at ``captures 0 grazes 4`` against ``captures 1 grazes 5``. That made the
    demo the one artifact in the repository that could not be regenerated, at the
    moment the repository locks, and it is the artifact the false HUD count was
    found in: after the lock nobody could re-render the frame that reading was
    taken from.

    Asserted end to end on the **bytes of the written PNGs**, not on a counter, because
    the claim is about the artifact and not about an intermediate. Driven at a
    committed fixture and a three-frame window so a clone runs it in a second.
    """
    from scripts import viewer_frames

    run = str(fixtures.arm("m9_stage_a"))
    monkeypatch.setattr(viewer_frames, "RUN", run)
    monkeypatch.setattr(viewer_frames, "DEMO_FRAMES", 3)
    monkeypatch.setattr(viewer_frames, "OUT", str(tmp_path))

    shots = []
    for attempt in ("first", "second"):
        assert viewer_frames.demo(seed=SEED, tag=attempt, start=0) == 0
        written = sorted((tmp_path / attempt).glob("*.png"))
        assert len(written) == 3, (attempt, written)
        shots.append([path.read_bytes() for path in written])

    assert shots[0] == shots[1], (
        "two demo runs at the same seed produced different frames, so the published "
        "artifact names no method that regenerates it"
    )
    # ...and the frames are not all identical to each other, which would make the
    # comparison above true for the wrong reason -- a frozen arena.
    assert len(set(shots[0])) == 3, "the three frames of one run are all the same image"


def test_the_frame_tool_seeds_the_policy_and_not_only_the_arena() -> None:
    """Both entry points seed torch, which is what makes the episode reproducible.

    ``reset(seed=...)`` seeds the environment's own generator and says nothing about
    the action stream. Sixteen scripts under ``scripts/`` already call
    ``torch.manual_seed``; ``viewer_frames`` was the one that did not, and the two
    seeds have to travel together or the layout is reproducible and the behaviour is
    not.
    """
    import inspect

    from scripts import viewer_frames

    for entry in (viewer_frames.demo, viewer_frames.main):
        source = inspect.getsource(entry)
        assert "torch.manual_seed(seed)" in source, entry.__name__
    # The seed reaches the operator, so a frame set names the command that made it.
    assert "seed {seed}" in inspect.getsource(viewer_frames.demo)


def test_the_frame_milestones_cover_the_whole_episode() -> None:
    """Milestones are derived from the run's own ``max_cycles``, not a literal set.

    ``frozenset({30, 60, 120, 199})`` was built for a 200-cycle episode. The run the
    tool now points at is 400, so the entire second half of every episode produced no
    frame -- and a second hard-coded literal would stale again the next time ``RUN``
    moves, which is the defect and not the number.
    """
    from scripts.viewer_frames import episode_milestones

    for length in (50, 200, 400, 1000):
        milestones = episode_milestones(length)
        assert milestones, length
        assert max(milestones) == length - 1, (length, sorted(milestones))
        assert min(milestones) >= 0, (length, sorted(milestones))
        assert all(0 <= step < length for step in milestones), length
        # The late half of the episode is covered, which is what 400 lost -- and the
        # milestone that covers it has to be STRICTLY INSIDE the second half rather
        # than merely past its midpoint. ``any(step > length // 2)``
        # could not fail, because episode_milestones adds ``max_cycles - 1`` by
        # construction and that exceeds ``max_cycles // 2`` for every length above 1.
        # Sabotaged to MILESTONE_FRACTIONS = (0.05, 0.06, 0.07) -- every milestone
        # inside the first 7% of the episode, which IS the defect -- the old
        # assertion passed.
        interior = [step for step in milestones if length // 2 < step < length - 1]
        assert interior, (
            f"no milestone falls strictly inside the second half of a {length}-step "
            f"episode: {sorted(milestones)}. The last step alone is not coverage."
        )
    assert len(episode_milestones(400)) >= 4
    assert episode_milestones(200) != episode_milestones(400)
    # And the headline claim, which until now lived only in a source comment at
    # scripts/viewer_frames.py: the fractions reproduce the original 200-cycle set
    # exactly, so repointing RUN did not quietly re-choose which steps get a frame.
    # A figure asserted in a comment is the thing this project counts assertions to
    # avoid; (0.2, 0.4, 0.8) gives {40, 80, 160, 199} and passed everything above.
    assert episode_milestones(200) == frozenset({30, 60, 120, 199})
    assert episode_milestones(400) == frozenset({60, 120, 240, 399})


# --- What the body and the panel now say ------------------------------------
#
# This is the first section in this file that asserts about PIXELS, and it does so
# because the newest marks cannot be read off a string: a silhouette, a ring
# and a tick are only claims until something counts them in a frame. Each test
# measures a property of the drawn image -- a fill ratio, a colour's pixel count, a
# column position -- rather than the constant that produced it, because an assertion
# that reads back the constant it drew with passes on a renderer that draws nothing.

# Fill fractions of the two silhouettes, MEASURED off rendered frames rather than
# computed from the vertex tables: the dart came out at 0.348 (12-agent default,
# radius 9) and 0.211 (radius 97), the pentagon at 0.889 and 0.779. The gap is
# 0.54 and 0.57 respectively, so a bound of 0.25 is a wide margin on the closest
# case and still fails instantly if the two teams are drawn with the same shape.
SILHOUETTE_GAP = 0.25
PREDATOR_FILL_CEILING = 0.55
PREY_FILL_FLOOR = 0.70
# Big enough that a prey body is 54px across rather than 5, so a pentagon is a
# pentagon and not four pixels of rounding. 3 obstacles because _spawn_obstacles
# cannot place 6 with margins in an arena this small.
CLOSE_UP: dict[str, float | int] = {
    "arena_size": 40.0,
    "num_obstacles": 3,
    "num_food": 4,
}
# A roster with dormant slots, so a birth has somewhere to go and a female can be
# made pregnant without the arena refusing to have sexes at all.
BREEDING = ReproductionConfig(enabled=True, extra_predator_slots=4, extra_prey_slots=8)


def _plain_env(**kwargs: object) -> ApexMatrixEnv:
    """Return a reset env with NO view state, so only the always-drawn marks appear.

    ``render_overlays`` is left unset on purpose: ``_overlay_enabled`` is then False
    for every overlay, so no bar, trail, targeting line, strike arc or sensor ray can
    land in a patch a pixel assertion is counting, and no agent is selected so no
    selection ring is drawn either.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array", identity=IdentityConfig(visible=False), **kwargs
    )
    env.reset(seed=SEED)
    return env


def _drawn_radius(env: ApexMatrixEnv, row: int) -> int:
    """Return the radius ``_draw_agents`` will use for ``row``, by its own rule."""
    body = AGENT_RADIUS * (WINDOW_PX / env.arena_size)
    if bool(env.world.is_predator[row]):
        return max(int(body * PREDATOR_DRAW_SCALE), 9)
    return max(int(body), 5)


def _park_alone(env: ApexMatrixEnv, agent_id: str, orientation: float) -> int:
    """Leave one agent alive in the middle of the arena, facing ``orientation``."""
    world = env.world
    row = world.agent_index[agent_id]
    world.alive[:] = False
    world.alive[row] = True
    world.food_active[:] = False
    world.positions[row] = (env.arena_size / 2.0, env.arena_size / 2.0)
    world.orientations[row] = orientation
    return row


def _body_fill(env: ApexMatrixEnv, row: int) -> float:
    """Return the fraction of the body's own disc that is not background.

    Colour is discarded -- every non-background pixel counts the same -- so this is
    the "separable with the colour removed" property and nothing else. Normalised by
    the disc's area, so it does not move with ``PREDATOR_DRAW_SCALE``: a viewer with
    no reference object cannot judge absolute size, and a test that could would be
    passing on the scale constant rather than on the shape.
    """
    frame = env.render()
    radius = _drawn_radius(env, row)
    centre = clamp_drawn_centre(env._to_pixels(env.world.positions[row]), radius)
    x, y = centre
    patch = frame[y - radius : y + radius + 1, x - radius : x + radius + 1]
    rows, columns = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disc = rows**2 + columns**2 <= radius**2
    lit = np.any(patch != np.array(COLOR_BACKGROUND, dtype=np.uint8), axis=-1)
    return float(np.count_nonzero(lit & disc)) / float(np.count_nonzero(disc))


def _is_number(token: str) -> bool:
    """Return whether ``token`` parses as a float, for reading a HUD line's figures."""
    try:
        float(token)
    except ValueError:
        return False
    return True


def test_the_render_never_writes_to_the_world() -> None:
    """A render leaves every world array byte-identical.

    ``render``'s docstring has always promised this and nothing checked it. It is
    the assertion that keeps the new marks out of the measurement layer by accident:
    every mark added late -- the silhouette, the health ring, the gestation ring, the
    exhaustion tick, the biological-time line -- reads an array the physics also
    writes, and a renderer that normalised, clipped or advanced one of them in place
    would change the trajectory of the episode it is supposed to be observing.

    Every array is snapshotted, not a sample of them, and the state is made
    non-trivial first: a uniform world of full health and zero gestation is one an
    accidental ``[:] = 0`` would leave looking untouched.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        reproduction=BREEDING,
        identity=IdentityConfig(visible=False),
        **CLOSE_UP,
    )
    env.reset(seed=SEED)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    state.selected = env.possible_agents[0]
    env.render_overlays = state
    try:
        world = env.world
        state.trails.record(world.positions, world.alive)
        females = np.flatnonzero(world.alive & (world.sex == SEX_FEMALE))
        assert females.size, "no female to make pregnant: the arena has no sexes"
        world.pregnant[females[0]] = True
        world.gestation[females[0]] = 17
        world.health[:] = np.linspace(11.0, MAX_HEALTH, world.health.size)
        world.stamina[:] = np.linspace(3.0, MAX_STAMINA, world.stamina.size)
        world.cooldown[:] = 2

        names = (
            "positions",
            "velocities",
            "orientations",
            "stamina",
            "health",
            "energy",
            "cooldown",
            "alive",
            "pregnant",
            "gestation",
            "sex",
            "mating_cooldown",
            "sire",
            "steps_since_struck",
            "food_active",
            "food_positions",
            "obstacle_positions",
            "obstacle_radii",
        )
        before = {name: getattr(world, name).copy() for name in names}
        step_before = world.step
        # The purity rule forbids THREE things and this test used to check one and
        # a twelfth of another: the world arrays, world.step, and ViewerState.overlays
        # alone. Sabotages that survived it: ``self._rng.random()``,
        # ``render_overlays.captures += 1``, ``render_overlays.flashes[0] = (True, 3)``
        # and ``render_overlays.selected_reward = 99.0``. The shipped code is pure --
        # the source was read to confirm it -- so this is a hollow guard over
        # correct behaviour, which is the state that lets the next round break it
        # silently. RNG is the worst of the three: a consumed draw desynchronises the
        # episode being observed from the episode that would have run.
        rng_before = copy.deepcopy(env._rng.bit_generator.state)
        view_before = copy.deepcopy(state)

        assert env.render() is not None
        for name in names:
            after = getattr(world, name)
            assert np.array_equal(after, before[name]), (
                f"render() moved world.{name}, so the renderer is not a reader and "
                "the episode it is watching is not the episode that would have run"
            )
            assert after.dtype == before[name].dtype, name
        assert world.step == step_before

        assert env._rng.bit_generator.state == rng_before, (
            "render() consumed the environment's random stream, so every draw the "
            "physics makes after this frame is a different draw and the episode on "
            "screen is not the episode that would have run unobserved"
        )
        # Every field of the view state, found from the dataclass rather than listed,
        # so a field added to ViewerState cannot quietly escape the guard.
        checked = 0
        for entry in fields(ViewerState):
            was = getattr(view_before, entry.name)
            now = getattr(state, entry.name)
            if entry.name == "trails":
                continue
            assert now == was, f"render() mutated render_overlays.{entry.name}"
            checked += 1
        assert checked == len(fields(ViewerState)) - 1, checked
        # ...and the trail ring buffer by its arrays, which no == would compare.
        assert state.trails is not None and view_before.trails is not None
        assert np.array_equal(state.trails._positions, view_before.trails._positions)
        assert np.array_equal(state.trails._valid, view_before.trails._valid)
        assert state.trails._next == view_before.trails._next
        assert state.trails._filled == view_before.trails._filled
    finally:
        env.close()


def test_the_two_teams_are_separable_without_colour() -> None:
    """A Predator body and a Prey body differ as SHAPES, measured off the pixels.

    Both are rendered alone at the arena centre on the same heading and the fraction
    of each body's own disc that is drawn is compared. Colour never enters it -- any
    non-background pixel counts -- and neither does size, because the fraction is
    normalised by the disc each body was clamped for. What is left is silhouette: a
    notched dart fills about a fifth of its circle and a pentagon about four fifths.

    Run at two scales, because at the 12-agent default a Prey body is five pixels
    across and any small shape rasterises towards a disc; the close-up is where the
    two silhouettes are actually silhouettes, and the default is where the viewer
    will really see them.
    """
    for close_up in ({}, CLOSE_UP):
        # No terrain at all: an obstacle disc under a body would be counted as drawn
        # pixels and both silhouettes would measure as full. Found by this test
        # failing at 1.0 on the close-up, where three obstacles cover much of a 40 m
        # arena.
        bare = {**close_up, "num_obstacles": 0, "num_food": 0}
        for orientation in (0.0, 0.7, 1.9, 3.4, 5.1):
            env = _plain_env(**bare)
            try:
                row = _park_alone(env, "predator_0", orientation)
                predator = _body_fill(env, row)
                row = _park_alone(env, "prey_0", orientation)
                prey = _body_fill(env, row)
            finally:
                env.close()
            where = f"{'close-up' if close_up else 'default'} theta {orientation}"
            assert predator < PREDATOR_FILL_CEILING, (where, predator)
            assert prey > PREY_FILL_FLOOR, (where, prey)
            assert prey - predator > SILHOUETTE_GAP, (where, predator, prey)


def test_a_rotated_silhouette_never_leaves_the_disc_that_was_clamped() -> None:
    """No vertex of either body, at any heading, is further out than its radius.

    ``clamp_drawn_centre`` nudges a body inward by exactly ``radius``, so this is the
    property that keeps the clip closed now that the body is a polygon rather than
    a disc: a triangle rotated 45 degrees reaches further than the circle inscribed in
    the square it fits, and a silhouette whose circumscribed radius exceeded the clamp
    radius would poke through an arena wall where the old disc could not.

    Asserted over a full turn at half-degree steps rather than at the four cardinal
    headings, and against the vertices the renderer actually draws rather than against
    the fraction table.
    """
    for radius in (5, 9, 17, 97):
        for step in range(720):
            orientation = step * math.pi / 360.0
            for is_predator in (True, False):
                points = silhouette_points((300, 300), radius, orientation, is_predator)
                assert len(points) >= 3, (radius, is_predator)
                for x, y in points:
                    reach = math.hypot(x - 300, y - 300)
                    assert reach <= radius + 1e-9, (
                        f"a vertex reaches {reach:.4f} from a body clamped for "
                        f"{radius}px at theta {orientation:.4f}"
                    )
    # And the two tables are different shapes, so the loop above is not comparing a
    # silhouette with itself.
    assert PREDATOR_SILHOUETTE != PREY_SILHOUETTE
    assert len(PREDATOR_SILHOUETTE) != len(PREY_SILHOUETTE)


def test_the_silhouette_faces_the_heading_and_not_its_mirror_image() -> None:
    """The body's nose is on the heading, in SCREEN coordinates.

    Screen y is inverted relative to world y. Getting that wrong draws every animal
    facing the reflection of its heading, which is invisible in a still frame and
    turns a Prey fleeing into a Prey charging.

    The nose vertex is the one at the full radius: at a heading of pi/2 -- north in
    the world -- it must be ABOVE the centre on screen, which is a smaller y.
    """
    for is_predator in (True, False):
        east = silhouette_points((300, 300), 40, 0.0, is_predator)[0]
        assert east[0] > 300 and abs(east[1] - 300) < 1e-6, east
        north = silhouette_points((300, 300), 40, math.pi / 2.0, is_predator)[0]
        assert north[1] < 300, f"world north drew as screen south: {north}"
        assert abs(north[0] - 300) < 1e-6, north
        south = silhouette_points((300, 300), 40, -math.pi / 2.0, is_predator)[0]
        assert south[1] > 300, south


def test_a_wounded_body_renders_differently_from_a_healthy_one() -> None:
    """Same agent, same position, same heading, less health: a different image.

    A wound has a tactical consequence -- ``wounded_speed_floor`` caps a damaged
    animal's speed -- so it has to be legible on the body rather than in a three-pixel
    bar inside an overlay that can be switched off. The deficit is drawn in
    :data:`COLOR_WOUND`, so the count of those pixels is the wound.
    """
    env = _plain_env(**CLOSE_UP)
    try:
        row = _park_alone(env, "prey_0", 0.9)
        world = env.world
        world.health[row] = MAX_HEALTH
        healthy = env.render().copy()
        assert _arena_pixels(healthy, COLOR_WOUND) == 0
        healthy_ring = _arena_pixels(healthy, COLOR_HEALTH)
        assert healthy_ring > 0, "no health ring was drawn at all"

        seen = [healthy_ring]
        for health in (75.0, 40.0, 5.0):
            world.health[row] = health
            frame = env.render().copy()
            assert not np.array_equal(
                frame, healthy
            ), f"a body at {health} health is pixel-identical to a whole one"
            assert _arena_pixels(frame, COLOR_WOUND) > 0, health
            seen.append(_arena_pixels(frame, COLOR_HEALTH))
        # The ring shortens monotonically as health falls.
        assert seen == sorted(seen, reverse=True), seen

        # And the wound is just as visible against a wall as in the
        # open. The health ring is drawn OUTSIDE the silhouette, so before the clamp
        # was raised to the outermost drawn radius a wounded animal at the edge of
        # the arena lost most of the mark that says so.
        world.health[row] = 40.0
        middle = float(env.arena_size) / 2.0
        world.positions[row] = (middle, middle)
        open_ground = env.render()
        reference = (
            _arena_pixels(open_ground, COLOR_HEALTH),
            _arena_pixels(open_ground, COLOR_WOUND),
        )
        edge = float(env.arena_size)
        for place in ((0.0, middle), (edge, middle), (0.0, 0.0), (edge, edge)):
            world.positions[row] = place
            frame = env.render()
            here = (
                _arena_pixels(frame, COLOR_HEALTH),
                _arena_pixels(frame, COLOR_WOUND),
            )
            assert here == reference, (
                f"a wounded prey at {place} draws {here} of health/wound ring "
                f"against {reference} in the open"
            )
    finally:
        env.close()


def test_the_exhaustion_tick_moves_when_the_threshold_moves() -> None:
    """Two configs, two tick positions, in the offset AND in the drawn pixels.

    The threshold is ``exhaustion_threshold * MAX_STAMINA`` read from the run's own
    metabolism block -- the same quantity :meth:`_exhaustion_authority` computes -- and
    it is not a module constant and not 0.5. A tick drawn at a fixed place would be a
    decoration that lies about every arm whose threshold was tuned.
    """
    columns: list[set[int]] = []
    offsets: list[int] = []
    for threshold in (0.15, 0.5, 0.85):
        env = ApexMatrixEnv(
            render_mode="rgb_array",
            identity=IdentityConfig(visible=False),
            metabolism=MetabolismConfig(exhaustion_threshold=threshold),
            **CLOSE_UP,
        )
        env.reset(seed=SEED)
        state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
        state.selected = None
        state.overlays = dict.fromkeys(OVERLAY_ORDER, False)
        state.overlays["bars"] = True
        env.render_overlays = state
        try:
            _park_alone(env, "prey_0", 0.0)
            assert env.exhaustion_tick_fraction() == pytest.approx(threshold)
            offsets.append(env.exhaustion_tick_offset())
            frame = env.render()
            lit = np.argwhere(
                np.all(frame == np.array(COLOR_EXHAUSTION_TICK, np.uint8), axis=-1)
            )
            assert lit.size, f"no tick was drawn at threshold {threshold}"
            columns.append({int(column) for _, column in lit})
        finally:
            env.close()
    assert offsets == sorted(offsets) and len(set(offsets)) == 3, offsets
    assert all(columns[index] != columns[index + 1] for index in range(2)), columns
    assert max(columns[0]) < min(columns[2]), (columns[0], columns[2])


def test_a_predator_at_the_top_wall_keeps_its_bars_and_its_exhaustion_tick() -> None:
    """The bar stack survives the top wall, which is where it used to disappear.

    Stated as the measured state rather than as a sweep, so the specific reading is
    pinned and not only the general property:

    ======================  =========  ================
    position                stamina    exhaustion tick
    ======================  =========  ================
    arena centre            63px       7px
    top wall (before fix)   **0px**    **0px**
    ======================  =========  ================

    ``_draw_bars`` stacks upward from ``centre[1] - radius``, reaching
    :data:`BAR_STACK_PX` = 21px above the body for a Predator's three readings; the
    clamp guaranteed only 14. Not degraded, **gone** -- and the exhaustion tick is a
    deliverable of this round required by name, guarded until now only at the arena
    centre.

    Full bars are avoided on purpose: a full stamina bar paints over its own
    background, so ``COLOR_BAR_BG`` would read zero everywhere and prove nothing.
    """
    env, state = _solo_env(bars=True)
    try:
        world = env.world
        row = world.agent_index["predator_1"]
        world.alive[:] = False
        world.alive[row] = True
        world.stamina[row] = MAX_STAMINA * 0.6
        world.energy[row] = MAX_ENERGY * 0.5
        world.cooldown[row] = max(STRIKE_COOLDOWN_STEPS // 2, 1)
        edge = float(env.arena_size)
        middle = edge / 2.0

        world.positions[row] = (middle, middle)
        frame = env.render()
        reference = {
            name: _arena_pixels(frame, color)
            for name, color in (
                ("bar_bg", COLOR_BAR_BG),
                ("stamina", COLOR_STAMINA),
                ("energy", COLOR_ENERGY),
                ("cooldown", COLOR_COOLDOWN),
                ("tick", COLOR_EXHAUSTION_TICK),
            )
        }
        for name, count in reference.items():
            assert count > 0, (name, reference)

        for place in (
            (middle, edge),
            (0.0, edge),
            (edge, edge),
            (middle, 0.0),
            (0.0, 0.0),
        ):
            world.positions[row] = place
            frame = env.render()
            here = {
                name: _arena_pixels(frame, color)
                for name, color in (
                    ("bar_bg", COLOR_BAR_BG),
                    ("stamina", COLOR_STAMINA),
                    ("energy", COLOR_ENERGY),
                    ("cooldown", COLOR_COOLDOWN),
                    ("tick", COLOR_EXHAUSTION_TICK),
                )
            }
            assert here == reference, (
                f"a predator at {place} draws {here} of bar stack against "
                f"{reference} in the open"
            )
    finally:
        env.close()


def test_the_pregnancy_indicator_is_drawn_only_for_a_pregnant_female() -> None:
    """The gestation ring appears on the mother and on nobody else, and it advances.

    ``world.pregnant`` has never been drawn in this project, though an entire
    measurement round was spent on it. Two marks are asserted separately because
    they answer different questions: the dim closed ring says she is carrying **at
    all**, which a progress arc alone cannot on the step of conception, and the
    bright arc says **how far along**.

    The state is built synthetically. Waiting for a training run to reach a pregnancy
    would make this test depend on a policy's behaviour, which is not what is under
    test and is not reproducible on a clone.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        reproduction=BREEDING,
        identity=IdentityConfig(visible=False),
        **CLOSE_UP,
    )
    env.reset(seed=SEED)
    try:
        world = env.world
        females = np.flatnonzero(world.alive & (world.sex == SEX_FEMALE))
        assert females.size >= 1
        mother = int(females[0])

        barren = env.render().copy()
        assert _arena_pixels(barren, COLOR_PREGNANT_DIM) == 0
        assert _arena_pixels(barren, COLOR_PREGNANT) == 0

        world.pregnant[mother] = True
        world.gestation[mother] = 0
        conceived = env.render().copy()
        assert _arena_pixels(conceived, COLOR_PREGNANT_DIM) > 0, (
            "a female pregnant at gestation 0 is drawn exactly like a barren one, so "
            "the indicator says 'nearly due' and 'not pregnant' with one picture"
        )
        assert _arena_pixels(conceived, COLOR_PREGNANT) == 0

        # ...and the arc grows with the clock, against the run's own gestation_steps.
        term = env.reproduction.gestation_steps
        progress = []
        for elapsed in (term // 4, term // 2, term - 1):
            world.gestation[mother] = elapsed
            progress.append(_arena_pixels(env.render(), COLOR_PREGNANT))
        assert progress == sorted(progress), progress
        assert progress[0] > 0 and progress[-1] > progress[0], progress

        # The indicator survives a wall and a corner. This is the measurement that
        # opened the ring-clip case -- a pregnant female at drawn radius 5 read
        # 144px of gestation arc at the arena centre, 41px at the left wall and 19px
        # in the bottom-left corner, **87% invisible**, on the one indicator this
        # round exists to add. Every ring test parked its subject at the centre, so
        # nothing saw it.
        world.alive[:] = False
        world.alive[mother] = True
        world.gestation[mother] = term // 2
        middle = float(env.arena_size) / 2.0
        world.positions[mother] = (middle, middle)
        open_ground = env.render()
        reference = _arena_pixels(open_ground, COLOR_PREGNANT_DIM) + _arena_pixels(
            open_ground, COLOR_PREGNANT
        )
        assert reference > 0
        edge = float(env.arena_size)
        for place in ((0.0, middle), (middle, edge), (0.0, 0.0), (edge, edge)):
            world.positions[mother] = place
            frame = env.render()
            ink = _arena_pixels(frame, COLOR_PREGNANT_DIM) + _arena_pixels(
                frame, COLOR_PREGNANT
            )
            assert abs(ink - reference) <= RING_INK_SLACK_PX, (
                f"a pregnant female at {place} draws {ink}px of gestation ring "
                f"against {reference}px in the open"
            )

        # Nobody else wears one. Emptying the mother's row must empty the frame.
        world.pregnant[mother] = False
        world.gestation[mother] = 0
        assert _arena_pixels(env.render(), COLOR_PREGNANT_DIM) == 0
        assert _arena_pixels(env.render(), COLOR_PREGNANT) == 0
    finally:
        env.close()


def test_the_heading_nose_line_is_drawn_and_points_along_the_heading() -> None:
    """The nose line exists in the frame, and on the heading side of the body.

    Deleting the ``pygame.draw.line`` in ``_draw_agents`` passed all 76 viewer tests.
    The standing requirement is that heading "must not become *less* legible than it
    is now", and the line was deliberately kept because a pentagon is
    only weakly directional -- but nothing held it there.

    :data:`COLOR_HUD` is the nose line's colour and, within the arena, nothing else
    uses it: the HUD text is drawn in it too and is excluded by
    :func:`_arena_pixels`. Asserted as presence **and** as direction, so neither
    deleting the line nor pointing it backwards survives.

    **The y axis is now swept too, and the previous version's docstring promised
    that without delivering it.** It tested only theta = 0 and theta = pi,
    where ``sin(theta)`` is zero, so it constrained the x axis alone -- inverting the
    screen-y convention in the nose line, ``centre[1] + sin(theta) * reach``, left all
    462 tests passing. That is the same inversion ``silhouette_points``' own docstring
    calls *"invisible in a still"*: guarded for the polygon by
    ``test_the_silhouette_faces_the_heading_and_not_its_mirror_image`` and, until now,
    unguarded for the line -- so **the nose and the body could be made to disagree with
    a green suite.** Screen y grows downward, so world north is a SMALLER row index.
    """
    env, state = _solo_env()
    try:
        row = env.world.agent_index["prey_3"]
        env.world.alive[:] = False
        env.world.alive[row] = True
        middle = float(env.arena_size) / 2.0
        cases = (
            (0.0, "east", "columns", "greater"),
            (math.pi, "west", "columns", "less"),
            (math.pi / 2.0, "north", "rows", "less"),
            (-math.pi / 2.0, "south", "rows", "greater"),
        )
        for orientation, ahead, axis, direction in cases:
            env.world.positions[row] = (middle, middle)
            env.world.orientations[row] = orientation
            frame = env.render()
            assert _arena_pixels(frame, COLOR_HUD) > 0, (
                "no nose line in the frame: heading is now carried by the silhouette "
                "alone, which the legibility requirement forbids"
            )
            lit = np.argwhere(
                np.all(
                    frame[:WINDOW_PX] == np.array(COLOR_HUD, np.uint8),
                    axis=-1,
                )
            )
            body_x, body_y = env._to_pixels(env.world.positions[row])
            values = lit[:, 1] if axis == "columns" else lit[:, 0]
            origin = body_x if axis == "columns" else body_y
            if direction == "greater":
                assert values.max() > origin, (ahead, int(values.max()), origin)
                assert values.min() >= origin - _drawn_radius(env, row), ahead
            else:
                assert values.min() < origin, (ahead, int(values.min()), origin)
                assert values.max() <= origin + _drawn_radius(env, row), ahead
    finally:
        env.close()


def test_a_reproduction_disabled_arena_draws_no_pregnancy_ring() -> None:
    """The pre-Milestone-9 arena is unchanged by the indicator that was added for M9.

    ``ReproductionConfig()`` defaults to disabled, where ``world.pregnant`` is
    all-False by construction, and every run this project trained before M9 replays
    in that arena.
    """
    env = _plain_env(**CLOSE_UP)
    try:
        assert env.reproduction.enabled is False
        frame = env.render()
        assert not np.any(env.world.pregnant)
        assert _arena_pixels(frame, COLOR_PREGNANT_DIM) == 0
        assert _arena_pixels(frame, COLOR_PREGNANT) == 0
    finally:
        env.close()


def test_an_obstacle_is_drawn_at_both_of_the_radii_it_enforces() -> None:
    """The sight radius and the collision radius are different, and both are drawn.

    ``collect_occluders`` hands the ray cast ``obstacle_radii``; the collision test in
    ``_apply_obstacle_collisions`` uses ``obstacle_radii + AGENT_RADIUS``. A flat disc
    said neither. The outer outline is measured off the frame by finding the widest
    run of :data:`COLOR_OBSTACLE_REACH` on the obstacle's own centre row, and compared
    against the collision radius computed here from the world's own array.
    """
    env = _plain_env(**CLOSE_UP)
    try:
        world = env.world
        world.alive[:] = False
        world.food_active[:] = False
        assert world.obstacle_radii.size
        frame = env.render()
        assert _arena_pixels(frame, COLOR_OBSTACLE_CORE) > 0
        assert _arena_pixels(frame, COLOR_OBSTACLE_REACH) > 0
        assert _arena_pixels(frame, COLOR_OBSTACLE) > 0

        scale = WINDOW_PX / env.arena_size
        centre = env._to_pixels(world.obstacle_positions[0])
        sight = max(int(float(world.obstacle_radii[0]) * scale), 1)
        expected = max(
            int((float(world.obstacle_radii[0]) + AGENT_RADIUS) * scale), sight + 1
        )
        band = np.argwhere(
            np.all(frame == np.array(COLOR_OBSTACLE_REACH, np.uint8), axis=-1)
        )
        near = [
            int(column)
            for row, column in band
            if abs(int(row) - centre[1]) <= 1 and int(column) > centre[0]
        ]
        assert near, "the collision outline was not found beside the obstacle centre"
        assert max(near) - centre[0] == pytest.approx(expected, abs=2), (
            max(near) - centre[0],
            expected,
        )
        # And the two radii really are different, so the pair of rings says something.
        assert expected > sight
    finally:
        env.close()


def test_the_hud_biological_time_matches_an_independent_starvation_time() -> None:
    """The HUD's biological line agrees with ``t_starve`` recomputed from the rates.

    Recomputed **here**, from ``MetabolismConfig``'s own fields, rather than by calling
    :func:`starvation_time` -- which is the function the renderer calls, so a test that
    called it too would agree with any bug in it. The arithmetic is two phases: an
    energy phase at the resting net drain, then a health phase at the starvation
    drain.

    Three metabolisms, because the whole point of calling the function rather than
    printing 18.718 is that a scaled arm has a different clock.
    """
    for metabolism in (
        MetabolismConfig(),
        scale_metabolism(MetabolismConfig(), 2.0),
        MetabolismConfig(base_drain=10.0, rest_regen=2.0, starvation_health_drain=25.0),
    ):
        env = ApexMatrixEnv(
            render_mode="rgb_array",
            metabolism=metabolism,
            identity=IdentityConfig(visible=False),
        )
        env.reset(seed=SEED)
        try:
            env.render()
            t_starve = MAX_ENERGY / (
                metabolism.base_drain - metabolism.rest_regen
            ) + MAX_HEALTH / (metabolism.starvation_health_drain)
            for step in (0, 47, 199, 1000):
                env.world.step = step
                starved = (step / DECISION_HZ) / t_starve
                line = env._hud_lines(env.world)[-1]
                assert line.startswith("bio "), line
                assert BIO_ANCHOR_NAME in line, line
                figures = [
                    float(token)
                    for token in line.replace("(", " ").replace(")", " ").split()
                    if _is_number(token)
                ]
                assert figures[0] == pytest.approx(starved, abs=5e-4), (line, starved)
                assert figures[1] == pytest.approx(
                    starved * BIO_ANCHOR_DAYS, abs=0.05
                ), (line, starved * BIO_ANCHOR_DAYS)
        finally:
            env.close()

    # The shipped 20-second episode is the worked example: 1.068
    # starvation-times, 15.0 days on the wolf anchor.
    env = ApexMatrixEnv(render_mode="rgb_array")
    env.reset(seed=SEED)
    try:
        env.render()
        env.world.step = 200
        assert (
            env._hud_lines(env.world)[-1]
            == "bio  1.068 t_starve   15.0 d (wolf anchor 14 d)"
        )
    finally:
        env.close()


def test_the_biological_line_says_so_when_the_starvation_clock_is_unbounded() -> None:
    """A zero starvation drain has no elapsed fraction, and the line says that.

    ``MetabolismConfig.__post_init__`` refuses a non-positive resting drain and does
    **not** refuse a zero ``starvation_health_drain``, so ``starvation_time`` returning
    ``inf`` is reachable rather than theoretical. Printing ``0.000 t_starve`` or
    ``nan d`` for it would be a false reading rather than a missing one.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        metabolism=MetabolismConfig(starvation_health_drain=0.0),
        identity=IdentityConfig(visible=False),
    )
    env.reset(seed=SEED)
    try:
        env.render()
        env.world.step = 120
        line = env._hud_lines(env.world)[-1]
        assert "infinite" in line, line
        assert "nan" not in line, line
        assert "t_starve" in line
        _assert_lines_fit(env)
    finally:
        env.close()


@pytest.mark.parametrize(
    "roster",
    [{}, {"num_predators": 32, "num_prey": 64}, {"num_predators": 48, "num_prey": 96}],
)
def test_the_biological_line_fits_the_panel_at_every_roster(
    roster: dict[str, int],
) -> None:
    """The new HUD line renders inside HUD_TEXT_PX, in the font it is drawn with.

    The last HUD line that was not width-checked overran by 166px and pushed
    ``food 12/12`` off the right edge of every frame this project ever produced. The
    line is measured at the longest reading it can have -- the biggest step count and
    the widest death columns -- rather than at reset, where every figure is narrowest.

    The panel arithmetic is asserted alongside it, because a line that fits the width
    and lands under the legend is just as unreadable: four large lines run to
    ``HUD_LINE_TOP_PX + 4 * HUD_LINE_STEP_PX``, which must clear ``LEGEND_TOP_PX``.
    """
    env, _ = _rendered(**roster)
    try:
        env.world.alive[:] = False
        env.world.food_active[:] = False
        env.world.step = env.world.max_steps
        _assert_lines_fit(env)
        lines = env._hud_lines(env.world)
        assert len(lines) == 4
        assert lines[-1].startswith("bio ")
        width = env._hud_font.size(lines[-1])[0]
        assert width <= HUD_TEXT_PX, f"{width}px > {HUD_TEXT_PX}px: {lines[-1]!r}"
        used = HUD_LINE_TOP_PX + len(lines) * HUD_LINE_STEP_PX
        assert used <= LEGEND_TOP_PX, f"{used}px of large lines runs into the legend"
        assert LEGEND_TOP_PX + 3 * LEGEND_STEP_PX <= HUD_PX
    finally:
        env.close()


# --- The HUD counts the unborn as unborn ------------------------------------
#
# `_hud_lines` reported deaths as `rows.size - live`, correct through Milestone 8 and
# false from Milestone 9 on, when the roster stopped being the population. At reset on
# a reproduction run the panel read `PRED 4/8 (4 dead)  PREY 8/16 (8 dead)` with twelve
# animals alive and nothing dead. Found by looking at frame 10 of the rendered demo.


def _repro_env(**kwargs: object) -> ApexMatrixEnv:
    """Return a reset arena with dormant rows in the roster and a rendered frame."""
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        reproduction=BREEDING,
        identity=IdentityConfig(visible=False),
        **kwargs,
    )
    env.reset(seed=SEED)
    env.render()
    return env


def test_nobody_is_dead_at_reset_on_a_reproduction_run() -> None:
    """At step 0 the panel reports zero deaths and names the unborn slots as unborn.

    The exact string, because the defect was in the arithmetic of a formatted line and
    a membership test would have passed on the broken one. Both numbers on each side
    of the slash are asserted: ``PRED 5/8`` with three of those eight never born is a
    second false statement hiding inside the first.
    """
    env = _repro_env()
    try:
        world = env.world
        assert len(world.agent_ids) == 24
        assert int(np.count_nonzero(world.alive)) == 12
        assert int(np.count_nonzero(world.dormant)) == 12
        assert env._hud_lines(world)[0] == (
            "step    0/1000  PRED 4/4 0d 4u  PREY 8/8 0d 8u"
        )
        for team in (PREDATOR, PREY):
            live, ever_lived, unborn = env._team_census(world, team)
            assert ever_lived == live, (team, live, ever_lived)
            assert ever_lived - live == 0, "somebody is dead before the first step"
            assert unborn == (4 if team == PREDATOR else 8)
    finally:
        env.close()


def test_a_death_on_a_reproduction_run_reads_as_exactly_one_death() -> None:
    """One agent dies, the count goes to one, and the unborn count does not move."""
    env = _repro_env()
    try:
        world = env.world
        victim = int(world.team_rows(PREY, alive_only=False)[0])
        assert bool(world.alive[victim]) and not bool(world.dormant[victim])
        world.alive[victim] = False
        live, ever_lived, unborn = env._team_census(world, PREY)
        assert (live, ever_lived, unborn) == (7, 8, 8), (live, ever_lived, unborn)
        assert env._hud_lines(world)[0] == (
            "step    0/1000  PRED 4/4 0d 4u  PREY 7/8 1d 8u"
        )
        # ...and a dormant slot going live is a birth, not a resurrection: it moves
        # the ever-lived count up and the unborn count down, and leaves deaths alone.
        newborn = int(np.flatnonzero(world.dormant & ~world.is_predator)[0])
        world.dormant[newborn] = False
        world.alive[newborn] = True
        assert env._team_census(world, PREY) == (8, 9, 7)
        assert env._hud_lines(world)[0] == (
            "step    0/1000  PRED 4/4 0d 4u  PREY 8/9 1d 7u"
        )
    finally:
        env.close()


def test_the_death_count_still_tracks_deaths_with_reproduction_disabled() -> None:
    """The pre-Milestone-9 arena still counts its dead, and the line is unchanged.

    **This is the assertion that catches the trap in the obvious fix.**
    ``_spawn_sexes`` takes no draw and returns ``SEX_NONE`` for every row while
    reproduction is disabled, so a naive ``ever_lived = sex != SEX_NONE`` reports
    **zero deaths in every arena Milestones 1 through 8 ran in** -- a worse defect
    than the one being fixed, and one that passes every other test in this file.

    The formatted line is also asserted byte for byte against what it printed before
    the fix, because every run this project trained before Milestone 9 replays in
    this arena and none of their frames should change.
    """
    env = ApexMatrixEnv(render_mode="rgb_array", identity=IdentityConfig(visible=False))
    env.reset(seed=SEED)
    try:
        env.render()
        world = env.world
        assert env.reproduction.enabled is False
        assert not np.any(world.dormant), "a disabled arena has no dormant rows"
        assert not np.any(world.sex != SEX_NONE), "a disabled arena assigns no sex"
        assert env._hud_lines(world)[0] == (
            "step    0/1000  PRED 4/4 (0 dead)  PREY 8/8 (0 dead)"
        )
        world.alive[world.team_rows(PREDATOR, alive_only=False)[:3]] = False
        world.alive[world.team_rows(PREY, alive_only=False)[:5]] = False
        assert env._team_census(world, PREDATOR) == (1, 4, 0)
        assert env._team_census(world, PREY) == (3, 8, 0)
        assert env._hud_lines(world)[0] == (
            "step    0/1000  PRED 1/4 (3 dead)  PREY 3/8 (5 dead)"
        )
    finally:
        env.close()


def test_the_two_ever_lived_rules_agree_where_both_are_defined() -> None:
    """``~dormant`` and ``sex != SEX_NONE`` name the same rows in a breeding arena.

    The obvious fix specifies the ``sex`` rule; the renderer uses ``world.dormant``
    because it needs no conditional. Both halves of that premise were verified
    against the source -- ``_activate_slot`` writes ``sex`` at a birth and nothing
    clears it on death -- and this asserts the consequence rather than leaving it as a
    reading of the code: through a death and a birth, the two rules agree row for row.

    Where they do **not** agree is the reproduction-disabled arena, which is the trap,
    and that is pinned by the test above.
    """
    env = _repro_env()
    try:
        world = env.world
        assert np.array_equal(~world.dormant, world.sex != SEX_NONE)
        world.alive[int(world.team_rows(PREY, alive_only=False)[0])] = False
        assert np.array_equal(~world.dormant, world.sex != SEX_NONE), (
            "death cleared one of the two, so a corpse is no longer counted as "
            "having lived"
        )
        newborn = int(np.flatnonzero(world.dormant & ~world.is_predator)[0])
        env._activate_slot(newborn, int(world.team_rows(PREY)[0]))
        assert bool(world.alive[newborn]) and not bool(world.dormant[newborn])
        assert float(world.sex[newborn]) != SEX_NONE
        assert np.array_equal(~world.dormant, world.sex != SEX_NONE)
    finally:
        env.close()


def _widest_census_line(env: ApexMatrixEnv) -> tuple[int, str]:
    """Return the widest line ``_census_line`` can produce for this env's roster.

    Enumerated over **every reachable ``(live, ever_lived)`` pair** for each team, by
    driving ``world.alive`` and ``world.dormant`` and calling the real method -- not by
    re-deriving its format string in the test, which would only assert that two copies
    of a template agree.

    The two teams are maximised independently, which is exact rather than a shortcut:
    the drawn font is monospace (every glyph 12px, asserted below), so the line's width
    is its character count and the two group lengths simply add.
    """
    world = env.world
    world.step = world.max_steps
    best: list[tuple[int, str]] = []
    for team in (PREDATOR, PREY):
        rows = world.team_rows(team, alive_only=False)
        roster = int(rows.size)
        longest = (0, "")
        for ever in range(roster + 1):
            world.dormant[rows] = True
            world.dormant[rows[:ever]] = False
            for live in range(ever + 1):
                world.alive[rows] = False
                world.alive[rows[:live]] = True
                line = env._census_line(world)
                if len(line) > longest[0]:
                    longest = (len(line), line)
        best.append(longest)
    # Reassemble: each team at its own worst, which the monospace additivity permits.
    predator_group = best[0][1].split("  ")[1]
    prey_group = best[1][1].split("  ")[2]
    stem = best[0][1].split("  ")[0]
    worst = f"{stem}  {predator_group}  {prey_group}"
    return env._hud_font.size(worst)[0], worst


@MONOSPACE_ONLY
def test_the_census_line_fits_at_every_reachable_state() -> None:
    """The counts line fits HUD_TEXT_PX at its true maximum, not at a chosen state.

    The previous guard built the right roster and then measured two
    hand-picked states, both 672px, while the true worst case at that roster was
    **720px -- over the 710px panel by 10, with ``82u)`` cut off the right edge.** The
    708px figure the docstring published maximised the roster fields and left the rest
    at one digit; in reality every field reaches two or three digits at once as soon as
    a reproduction arm has had both births and deaths, which is the ordinary state of
    the arm the viewer now points at. The guard mechanism was never broken -- it was
    aimed at the wrong states. The standing rule is that fixed-width structures are
    verified under the state change rather than at initialisation.

    So the states are **enumerated, not chosen**, and enumerated against the method
    itself.
    """
    # Monospace is what makes per-team maximisation exact rather than a heuristic.
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        num_predators=4,
        num_prey=8,
        identity=IdentityConfig(visible=False),
        reproduction=ReproductionConfig(
            enabled=True, extra_predator_slots=4, extra_prey_slots=8
        ),
    )
    env.reset(seed=SEED)
    try:
        env.render()
        advances = {env._hud_font.size(glyph)[0] for glyph in "0189MiW ()/du"}
    finally:
        env.close()
    # A precondition on the *drawn* font rather than on the system font list: the
    # two agree on a box that has consolas and on one that does not, but not on a
    # box where something else has substituted the face. Per-team maximisation is
    # exact only under a constant advance width; under a proportional face it is a
    # heuristic, and a heuristic is not what this test claims to be.
    if len(advances) != 1:
        pytest.skip(
            "the HUD font resolved to a proportional face "
            f"(advance widths {sorted(advances)}), so states cannot be enumerated "
            "exactly by maximising each team group independently"
        )

    # The shipped arm the viewer points at, and the widest roster the suite builds.
    for predators, prey, extra_p, extra_y in ((4, 8, 4, 8), (48, 96, 48, 96)):
        env = ApexMatrixEnv(
            render_mode="rgb_array",
            num_predators=predators,
            num_prey=prey,
            identity=IdentityConfig(visible=False),
            reproduction=ReproductionConfig(
                enabled=True,
                extra_predator_slots=extra_p,
                extra_prey_slots=extra_y,
            ),
        )
        env.reset(seed=SEED)
        state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
        env.render_overlays = state
        try:
            env.render()
            width, worst = _widest_census_line(env)
            assert width <= HUD_TEXT_PX, (
                f"the widest reachable counts line at roster "
                f"{predators + extra_p}/{prey + extra_y} is {width}px against "
                f"{HUD_TEXT_PX}px: {worst!r}"
            )
            # ...and the shortening is load-bearing rather than cosmetic: the
            # parenthesised form this replaced costs four characters, and at the
            # widest roster those four are exactly what put it over the panel.
            glyph = env._hud_font.size("0")[0]
            parenthesised = width + 4 * glyph
            if predators + extra_p >= 96:
                assert parenthesised > HUD_TEXT_PX, (
                    f"the parenthesised form would be {parenthesised}px, which fits, "
                    "so dropping the parentheses fixed nothing"
                )
                assert parenthesised == 720, parenthesised
        finally:
            env.close()


def test_the_census_line_fits_at_the_widest_roster_the_arena_can_build() -> None:
    """The abbreviated counts line fits HUD_TEXT_PX at the worst case, in its own font.

    48 + 48 predator rows and 96 + 96 prey rows, every one of them born and every one
    of them dead, at a five-digit step: the widest this line can be. Spelled out as
    ``(48 dead, 48 unborn)`` the same reading is 960px against a 710px panel, which is
    why the letters are abbreviated and glossed on the legend instead.

    The legend gloss is asserted with it, since an abbreviation nobody can expand is
    the same defect as an overrun.
    """
    env = ApexMatrixEnv(
        render_mode="rgb_array",
        num_predators=48,
        num_prey=96,
        identity=IdentityConfig(visible=False),
        reproduction=ReproductionConfig(
            enabled=True, extra_predator_slots=48, extra_prey_slots=96
        ),
    )
    env.reset(seed=SEED)
    state = ViewerState(trails=TrailBuffer(len(env.possible_agents)))
    env.render_overlays = state
    try:
        env.render()
        world = env.world
        world.dormant[:] = False
        world.alive[:] = False
        world.step = world.max_steps
        line = env._hud_lines(world)[0]
        assert line == ("step 1000/1000  PRED 0/96 96d 0u  PREY 0/192 192d 0u"), line
        _assert_lines_fit(env)
        # The widest reading of all: half born, half unborn, so both figures are at
        # their widest at once.
        world.dormant[:] = False
        world.dormant[world.team_rows(PREDATOR, alive_only=False)[48:]] = True
        world.dormant[world.team_rows(PREY, alive_only=False)[96:]] = True
        world.alive[:] = False
        widest = env._hud_lines(world)[0]
        assert widest == (
            "step 1000/1000  PRED 0/48 48d 48u  PREY 0/96 96d 96u"
        ), widest
        _assert_lines_fit(env)
        assert any(
            "d dead, u unborn" in line for line in env._legend_lines()
        ), "the counts line abbreviates but the legend does not say what to"
    finally:
        env.close()
