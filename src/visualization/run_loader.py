"""Rebuild a trained run's arena and policies from what the run itself saved.

The rule this module exists to enforce: a policy is watched in the arena it was
trained in, read from that run's own artifacts, never from a default or from
whatever ``configs/default.yaml`` happens to say today. A policy trained at 80 m
stepped through a 200 m arena produces observations off its training
distribution and behaviour that means nothing.

Two artifacts can supply the configuration. ``checkpoint.pt`` embeds the whole
:class:`~src.algorithms.mappo.TrainerConfig` and is preferred, because it cannot
disagree with the weights sitting beside it. ``summary.json`` carries the same
block and is the fallback for a run written before checkpointing existed -- it
lets the arena be reconstructed even when the weights are gone, which is exactly
the state Milestone 2 left ``runs/`` in.

Absence of weights is an error, never a silent fallback to random actions: a
random-action arena mistaken for a trained one is the single most expensive
misreading available here.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from src.agents.actor_critic import ACTION_DIM, OBS_DIM, ActorCritic, default_device
from src.algorithms.mappo import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_NAME,
    TEAMS,
    EnvConfig,
    PPOConfig,
    _from_mapping,
)
from src.envs.core_env import CarcassConfig, MetabolismConfig
from src.envs.observation import (
    IdentityConfig,
    ReproductionConfig,
    TraitConfig,
    global_state_dim,
)

SUMMARY_NAME = "summary.json"


class MissingCheckpointError(FileNotFoundError):
    """Raised when a run directory holds no saved weights."""


class RunConfigError(ValueError):
    """Raised when a run directory holds no readable environment config."""


def _read_json(path: Path) -> dict[str, Any]:
    """Return the parsed JSON object at ``path``."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(run_dir: str | Path) -> dict[str, Any]:
    """Return the raw checkpoint payload for ``run_dir``.

    Raises:
        MissingCheckpointError: No ``checkpoint.pt`` exists. The message names
            the trainer flag that produces one, because the usual cause is a run
            that predates checkpointing rather than a mistyped path.
        RunConfigError: The payload is not a format this loader understands.
    """
    path = Path(run_dir) / CHECKPOINT_NAME
    if not path.is_file():
        raise MissingCheckpointError(
            f"no saved weights at {path}. Runs produced before checkpointing "
            "existed keep only their CSVs and summary.json; re-train the config "
            "in that run's summary.json to get weights, or pass --random to "
            "watch the baseline instead."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    version = payload.get("format")
    if version != CHECKPOINT_FORMAT:
        raise RunConfigError(
            f"{path} has checkpoint format {version!r}, expected "
            f"{CHECKPOINT_FORMAT}."
        )
    return payload


def _config_section(directory: Path, section: str) -> dict[str, Any] | None:
    """Return one block of the run's saved config, or ``None`` if it has none.

    Prefers ``checkpoint.pt`` over ``summary.json``: the checkpoint cannot
    disagree with the weights sitting beside it, while ``summary.json`` is
    rewritten by hand often enough -- and by a later run into the same directory
    -- to be the less trustworthy of the two.
    """
    for name in (CHECKPOINT_NAME, SUMMARY_NAME):
        path = directory / name
        if not path.is_file():
            continue
        payload = (
            load_checkpoint(directory) if name == CHECKPOINT_NAME else _read_json(path)
        )
        block = payload.get("config", {}).get(section)
        if block:
            return block
    return None


def resolve_env_config(run_dir: str | Path) -> EnvConfig:
    """Return the :class:`EnvConfig` the run at ``run_dir`` was trained with.

    Raises:
        RunConfigError: Neither artifact exists, or neither carries an ``env``
            block. Defaulting here would silently invent an arena.
    """
    directory = Path(run_dir)
    env = _config_section(directory, "env")
    if env is None:
        raise RunConfigError(
            f"{directory} carries no environment config: expected an 'env' block "
            f"in {CHECKPOINT_NAME} or {SUMMARY_NAME}."
        )
    return _from_mapping(EnvConfig, env)


def resolve_roster_size(run_dir: str | Path) -> int:
    """Return the number of roster ROWS the run at ``run_dir`` was trained over.

    The roster, never the live population, and after Milestone 9 those are two
    different numbers: ``ApexMatrixEnv`` lays out ``num_predators +
    extra_predator_slots + num_prey + extra_prey_slots`` rows and keeps the extra ones
    dormant until a birth activates one. That count is ``len(possible_agents)``, which
    is what :class:`~src.algorithms.mappo.MAPPOTrainer` builds the critic from, so it is
    the only width a saved ``critic.trunk.0.weight`` can have.

    This function exists because every replay tool guessed at it instead. They took
    ``num_predators + num_prey`` -- 12 on the Milestone 9 arms against a roster of 24 --
    so :func:`global_state_dim` came out at 116 against the checkpoint's 224 and
    :func:`_check_widths` refused the run with a message saying a Milestone 9 checkpoint
    predates Milestone 9. No Milestone 9 run could be replayed by any tool, and the
    cause was a live-population default sitting where a roster size belongs. The
    trainer was already correct, which makes it an asymmetry rather than a design.

    ``test_a_milestone_9_checkpoint_loads_at_its_own_roster_width`` pins it against the
    real ``runs/m9_stage_a/seed0`` checkpoint rather than a synthetic one, because a
    synthetic width chosen to match the fix would have agreed with the broken default
    just as happily.
    """
    directory = Path(run_dir)
    env = resolve_env_config(directory)
    repro = resolve_reproduction_config(directory)
    return (
        env.num_predators
        + repro.extra_predator_slots
        + env.num_prey
        + repro.extra_prey_slots
    )


def resolve_ppo_config(run_dir: str | Path) -> PPOConfig:
    """Return the run's PPO config, for the network widths the weights need.

    ``hidden_dim`` is the load-bearing field: constructing an actor at the
    default 256 to hold weights trained at another width fails on a shape
    mismatch, and there is no reason to make the caller guess.
    """
    directory = Path(run_dir)
    ppo = _config_section(directory, "ppo")
    if ppo is None:
        raise RunConfigError(
            f"{directory} carries no PPO config: expected a 'ppo' block in "
            f"{CHECKPOINT_NAME} or {SUMMARY_NAME}."
        )
    return _from_mapping(PPOConfig, ppo)


def resolve_metabolism_config(run_dir: str | Path) -> MetabolismConfig:
    """Return the metabolic rates the run at ``run_dir`` was trained under.

    An **incomplete** block is refused as firmly as a missing one, and that is the
    whole point of resolving rather than constructing here. Milestone 3a's guard
    caught the missing section; a missing *field* fell straight through to
    :func:`_from_mapping`'s dataclass defaults, so ``runs/m3a_balance/seed*`` replayed
    with four Milestone 3b fields -- ``strike_damage``, ``health_regen``,
    ``health_regen_delay``, ``wounded_speed_floor`` -- that their policies never
    trained under. Verified: those runs' saved blocks hold 11 of the 16 fields, and
    the loader silently supplied 50.0, 3.0, 20 and 0.4. Same class of defect as the
    guard one level up, and just as invisible.

    **Milestone 3d widened the block again and this guard therefore refuses
    ``runs/m3c_sight/seed*`` as well**, for the one field ``strike_energy_cost``.
    That is the guard working rather than failing: those policies trained where a
    swing was free, and while the honest substitution happens to be the shipped
    default of 0.0, a loader that reasons about which missing field is safe to
    default is the loader that supplied four unsafe ones. The measurement they
    carried is not lost -- ``runs/m3d_cost_c000`` reproduces them weight for weight,
    which ``scripts/m3d_control_check.py`` asserts -- and the scripts that pointed
    at ``m3c_sight`` now point there.

    Defaults are **not** removed from :func:`_from_mapping`, which is the config
    authoring path: leaving a rate out of a YAML file to take the shipped value is
    legitimate. Replaying trained weights is the path where it is not.

    Raises:
        RunConfigError: The run's saved config carries no ``metabolism`` block --
            which means it predates Milestone 3a and its policies never experienced
            an energy drain at all -- or carries one that omits fields the arena now
            reads. Substituting today's rates would put those weights in an arena
            they never trained in: observations off their training distribution, and
            behaviour that means nothing, which is the exact failure this module
            exists to prevent. Re-train the config in that run's ``summary.json``, or
            watch ``--random``.
    """
    directory = Path(run_dir)
    metabolism = _config_section(directory, "metabolism")
    if metabolism is None:
        raise RunConfigError(
            f"{directory} carries no metabolism config: expected a 'metabolism' "
            f"block in {CHECKPOINT_NAME} or {SUMMARY_NAME}. Runs trained before "
            "Milestone 3a burned no energy and could not starve, so their "
            "policies cannot be read in today's arena."
        )
    absent = sorted(
        entry.name for entry in fields(MetabolismConfig) if entry.name not in metabolism
    )
    if absent:
        raise RunConfigError(
            f"{directory} records an incomplete metabolism block: missing "
            f"{absent}. Its policies never trained under whatever this build would "
            "default those to, so replaying them would measure a run that never "
            f"happened. Re-train the config in that run's {SUMMARY_NAME}, or pass "
            "--random."
        )
    return _from_mapping(MetabolismConfig, metabolism)


def resolve_traits_config(run_dir: str | Path) -> TraitConfig:
    """Return the per-team traits the run at ``run_dir`` was trained under.

    **An absent block resolves to the defaults, and that is the opposite of what
    :func:`resolve_metabolism_config` does one function up.** The asymmetry is
    deliberate and it rests on one fact rather than on convenience: every run in
    ``runs/`` that predates Milestone 5 was trained with a single global speed
    ceiling of ``MAX_SPEED`` and no hiding rule at all, because neither existed --
    and that is exactly ``TraitConfig()``. So the absent block is not a gap to be
    guessed at; it is a complete description of one arena, and there is only one
    candidate. The metabolism case is different in kind: those rates were a live
    tuning surface that moved four times, so a missing *field* there could stand for
    any of several arenas and the loader refused to pick one.

    That reasoning is only sound while the defaults stay pinned to the retired
    globals, so it is a test rather than a comment:
    ``test_the_absent_traits_block_is_the_pre_milestone_5_arena`` asserts both
    ceilings are ``MAX_SPEED``, that hiding is off, and that the golden physics
    master still reproduces -- and any future trait field added with a default that
    is not "off" fails it. Refusing the absent block instead is not an option worth
    having: it would refuse ``runs/m3d_cost_c000``, which is the reference arm this
    experiment compares against and is forbidden from retraining.

    An **incomplete** block is refused, exactly as metabolism's is. A block that is
    present was written by a build that knew about traits, so a field missing from it
    means that build and this one disagree about what the arena has in it, and there
    is no single arena the absence describes.

    Raises:
        RunConfigError: The run's saved config carries a ``traits`` block that omits
            fields this build reads.
    """
    directory = Path(run_dir)
    traits = _config_section(directory, "traits")
    if traits is None:
        return TraitConfig()
    absent = sorted(
        entry.name for entry in fields(TraitConfig) if entry.name not in traits
    )
    if absent:
        raise RunConfigError(
            f"{directory} records an incomplete traits block: missing {absent}. A "
            "block that is present was written by a build that knew about traits, so "
            "a field missing from it is a disagreement about what the arena contains "
            "rather than a pre-Milestone-5 run -- and unlike an absent block it "
            "describes no single arena. Re-train the config in that run's "
            f"{SUMMARY_NAME}, or pass --random."
        )
    return _from_mapping(TraitConfig, traits)


def resolve_carcass_config(run_dir: str | Path) -> CarcassConfig:
    """Return the carcass-sharing rule the run at ``run_dir`` was trained under.

    **An absent block resolves to the defaults**, on exactly the argument
    :func:`resolve_traits_config` makes one function up and for exactly one reason:
    every run in ``runs/`` that predates Milestone 7 divided one capture's worth of
    reward and one carcass's worth of energy among contributors by damage dealt,
    because that was the only rule there was -- and that is precisely
    ``CarcassConfig()``. The absent block is not a gap to guess at; it is a complete
    description of one arena and there is only one candidate.

    That reasoning holds only while the defaults stay pinned to the retired rule, so
    it is a test rather than a comment:
    ``test_the_absent_carcass_block_is_the_pre_milestone_7_arena`` asserts the credit
    is divided and ``carcass_share`` is 0.0, and any future field added here with a
    default that is not "the old arena" fails it. Refusing the absent block instead is
    not an option worth having -- it would refuse ``runs/m3d_cost_c000``, the reference
    arm this experiment is forbidden from retraining, and ``runs/m6_intent``, the arm
    the Milestone 7 comparison is actually against.

    An **incomplete** block is refused, exactly as traits' and metabolism's are: a
    block that is present was written by a build that knew about carcass sharing, so a
    missing field is a disagreement about what the arena contains rather than a
    pre-Milestone-7 run.

    Raises:
        RunConfigError: The run's saved config carries a ``carcass`` block that omits
            fields this build reads.
    """
    directory = Path(run_dir)
    carcass = _config_section(directory, "carcass")
    if carcass is None:
        return CarcassConfig()
    absent = sorted(
        entry.name for entry in fields(CarcassConfig) if entry.name not in carcass
    )
    if absent:
        raise RunConfigError(
            f"{directory} records an incomplete carcass block: missing {absent}. A "
            "block that is present was written by a build that knew about carcass "
            "sharing, so a field missing from it is a disagreement about what the "
            "arena contains rather than a pre-Milestone-7 run -- and unlike an absent "
            "block it describes no single arena. Re-train the config in that run's "
            f"{SUMMARY_NAME}, or pass --random."
        )
    return _from_mapping(CarcassConfig, carcass)


def resolve_reproduction_config(run_dir: str | Path) -> ReproductionConfig:
    """Return the reproduction block the run at ``run_dir`` was trained under.

    **An absent block resolves to the defaults**, on exactly the argument
    :func:`resolve_traits_config` and :func:`resolve_carcass_config` make and for
    exactly the same reason: every run in ``runs/`` that predates Milestone 9 had no
    sex, no dormant roster rows, nothing that could be born, and no pregnancy penalty,
    because none of it existed -- and that is precisely ``ReproductionConfig()``. The
    absence is not a gap to guess at; it is a complete description of one arena and
    there is only one candidate.

    That reasoning holds only while the defaults stay pinned to the retired arena, which
    ``test_the_absent_reproduction_block_is_the_pre_milestone_9_arena`` is what pins.

    **This block is NOT resolved the way ``identity`` is**, and the difference is worth
    stating because the two look alike. There is no ``IdentityConfig`` that describes a
    136-wide observation, so an absent identity block on a run whose weights are this
    build's width is refused rather than invented. ``ReproductionConfig()`` *does*
    describe the pre-Milestone-9 arena completely -- the three reproduction floats and
    the sex field are all zero under it -- so an absent block needs no refusal. Such a
    run is still unloadable, on **width**: it was trained at 144 and this build is 155.

    Raises:
        RunConfigError: The run's saved config carries a ``reproduction`` block that
            omits a field, which is a disagreement about what the arena contains rather
            than a pre-Milestone-9 run.
    """
    directory = Path(run_dir)
    reproduction = _config_section(directory, "reproduction")
    if reproduction is None:
        return ReproductionConfig()
    absent = [
        entry.name
        for entry in fields(ReproductionConfig)
        if entry.name not in reproduction
    ]
    if absent:
        raise RunConfigError(
            f"{directory} records an incomplete reproduction block: missing "
            f"{absent}. A block that is present was written by a build that knew "
            "about reproduction, so a field missing from it is a disagreement about "
            "what the arena contains "
            "rather than a pre-Milestone-9 run -- and unlike an absent block it "
            "describes no single arena. Re-train the config in that run's "
            f"{SUMMARY_NAME}, or pass --random."
        )
    return _from_mapping(ReproductionConfig, reproduction)


def resolve_identity_config(run_dir: str | Path) -> IdentityConfig:
    """Return the identity channel the run at ``run_dir`` was trained with.

    **An absent block resolves to ``visible=False``, which is the shipped default's
    opposite, and this is the only resolver here where those two differ.** Traits and
    carcass default an absence *to their own defaults*, because there was exactly one
    arena before each of them and the defaults are it. Identity cannot borrow that
    argument: the shipped default is ``visible=True``, so defaulting an absence would
    describe every run in ``runs/`` as an identity arm. What an absence does describe,
    exactly and with only one candidate, is a run that trained with **no identity
    channel** -- so that is what it resolves to.

    **What this deliberately does not claim, and the one hole it has to close itself.**
    A run with no identity block is 136 wide and this build is 144, and no
    ``IdentityConfig`` can express that. For the runs in ``runs/`` the guard is
    :func:`_check_widths`, which refuses their weights by name -- but that guard
    compares widths, so it cannot see the case it would matter most for: a checkpoint at
    **today's** 144 whose saved config carries no identity block at all would pass it
    and replay blind, with the report reading it as a pre-Milestone-8 arm. That is
    unreachable today only because ``asdict`` always writes the block, which is a
    property of the writer and not a guard. So the absence is refused here whenever a
    loadable checkpoint at today's width sits beside it, and accepted only where the
    weights cannot be today's -- which is what makes it honest to say the absence
    describes one arena.

    What the absence is *for* is the **weightless** paths. ``build_env`` needs no
    weights, so a pre-Milestone-8 arm's uniform-random control can still be re-measured
    at 144 -- and it must reproduce the frozen 136-wide control bit for bit, because a
    random policy reads no observation. That cross-check is the one thing Milestone 8
    can verify across the width change, and refusing the absence outright would have
    made it impossible to run.

    An **incomplete** block is refused, exactly as traits' and carcass' are: a block
    that is present was written by a build that knew about the identity channel, so a
    field missing from it is a disagreement about what the arena contains rather than a
    pre-Milestone-8 run, and unlike an absence it describes no single arena.

    Raises:
        RunConfigError: The run's saved config carries an ``identity`` block that omits
            fields this build reads, or carries none at all while holding weights this
            build could load.
    """
    directory = Path(run_dir)
    identity = _config_section(directory, "identity")
    if identity is None:
        _refuse_a_blind_arm_at_todays_width(directory)
        return IdentityConfig(visible=False)
    missing = sorted(
        entry.name for entry in fields(IdentityConfig) if entry.name not in identity
    )
    if missing:
        raise RunConfigError(
            f"{directory} records an incomplete identity block: missing {missing}. A "
            "block that is present was written by a build that knew about the identity "
            "channel, so a field missing from it is a disagreement about what the "
            "arena contains. Re-train the config in that run's "
            f"{SUMMARY_NAME}, or pass --random."
        )
    return _from_mapping(IdentityConfig, identity)


def _refuse_a_blind_arm_at_todays_width(directory: Path) -> None:
    """Refuse an absent identity block on a run whose weights are this build's width.

    The hole :func:`_check_widths` structurally cannot see, because it compares widths
    and this run's widths agree. An absent block resolves to ``visible=False``, so such
    a checkpoint would load, replay with the channel switched off, and be filed as a
    pre-Milestone-8 arm -- an identity arm silently measured as its own control. The
    same failure was found one block earlier, in the carcass rule, which is what
    argued for resolving this one too.

    Unreachable today: ``asdict`` writes every block of a ``TrainerConfig``, so no run
    this trainer produces can be 144 wide and blockless. That is a property of the
    writer, which is exactly the kind of reasoning this loader refuses to rest a replay
    on.

    Raises:
        RunConfigError: A checkpoint beside the absent block was trained at ``OBS_DIM``.
    """
    if not (directory / CHECKPOINT_NAME).is_file():
        return
    payload = load_checkpoint(directory)
    for team, entry in payload.get("teams", {}).items():
        tensor = entry.get("policy", {}).get("actor.trunk.0.weight")
        if tensor is None or int(tensor.shape[1]) != OBS_DIM:
            continue
        raise RunConfigError(
            f"{directory} records no identity block, but its '{team}' weights are "
            f"{OBS_DIM} wide -- this build's width. An absent block means a run "
            "trained with no identity channel, and a run trained without one is 136 "
            "wide, so both cannot be true. Replaying it would switch the channel "
            "off under a policy that may have trained with it and file the arm as its "
            "own control. _check_widths cannot catch this one: the widths agree. "
            f"Re-train the config in that run's {SUMMARY_NAME}, or pass --random."
        )


def _check_widths(
    directory: Path,
    team: str,
    weights: dict[str, Any],
    state_dim: int,
) -> None:
    """Refuse weights whose input widths do not match today's arena.

    The observation has been widened three times for the same reason -- a mechanic that
    could not work because the information was absent from it -- and each time **every**
    earlier checkpoint became unloadable. Milestone 3c went from 112 to 120 and gave the
    centralized state a seventh float per roster slot, because a wound was invisible to
    anything but its victim. Milestone 6.1 went from 120 to 136, five fields per
    neighbour instead of three, because a teammate's *motion* was invisible while the
    critic had been reading it since 3c. Milestone 8.1 went from 136 to 144 by appending
    an 8-wide one-hot of the acting agent's own slot within its team, because four
    Predators sharing one network were the same function of the same observation and so
    could not hold complementary roles at the same moment.

    Milestone 9 went from 144 to 155, and in **two** places rather than one: a sixth
    field per ranked neighbour -- that neighbour's sex, without which an agent cannot
    tell a mate from a rival and mating cannot be learned -- and three appended floats
    for the agent's own sex, pregnancy and gestation progress, without which a female
    slowed by carrying cannot perceive that she is carrying. It widened the centralized
    state to nine floats per roster slot for the reason 3c widened it to seven: a state
    the critic cannot represent is a state it cannot value.

    That is the accepted price all four times, and there is deliberately no
    compatibility shim: a policy trained on a 120-wide observation has no valid meaning
    in a 136-wide arena, and zero-padding it into one would produce plausible behaviour
    from a network being fed a channel it never saw. What is lost with those weights is
    measurement, so it was taken first: ``scripts/m6_frozen_m5.py`` holds every figure
    Milestone 6 compares against and ``scripts/m8_frozen_m7.py`` every figure Milestone
    8 does, each measured while its arms could still be loaded.

    The widths are read from the saved tensors rather than from a version field, so
    the message names the actual mismatch. ``load_state_dict`` would also fail, but
    on a shape it reports without saying which quantity changed or why.

    Raises:
        RunConfigError: An input width disagrees with this build's.
    """
    for name, expected, quantity in (
        ("actor.trunk.0.weight", OBS_DIM, "observation"),
        ("critic.trunk.0.weight", state_dim, "centralized state"),
    ):
        tensor = weights.get(name)
        if tensor is None:
            raise RunConfigError(
                f"{directory / CHECKPOINT_NAME} team '{team}' has no {name!r}, so "
                "its input widths cannot be checked."
            )
        found = int(tensor.shape[1])
        if found != expected:
            raise RunConfigError(
                f"{directory / CHECKPOINT_NAME} team '{team}' was trained on a "
                f"{found}-wide {quantity}; this build uses {expected}. Milestone 3c "
                "added a health channel to the local density block and to the "
                "centralized critic state, Milestone 6.1 added a neighbour's "
                "relative motion to that block -- a closing and a crossing channel per "
                "slot -- Milestone 8.1 appended an 8-wide one-hot of the acting "
                "agent's own slot within its team, and Milestone 9 added a sixth "
                "neighbour field for that neighbour's sex plus three floats for the "
                "agent's own sex, pregnancy and gestation, so pre-3c, pre-6.1, pre-8.1 "
                "and pre-9 weights alike cannot be read in today's arena at all. There "
                "is no shim, by design. Re-train the config in that "
                f"run's {SUMMARY_NAME}, or pass --random."
            )


def load_team_policies(
    run_dir: str | Path,
    num_agents: int | None = None,
    device: torch.device | None = None,
) -> dict[str, ActorCritic]:
    """Return one evaluation-mode :class:`ActorCritic` per team.

    Args:
        run_dir: Run directory holding ``checkpoint.pt``.
        num_agents: Roster size fixing the centralized state width. Derived from
            the run's own ``EnvConfig`` **and its own ``ReproductionConfig``** when
            omitted -- see :func:`resolve_roster_size`, and note that the live
            population is the wrong number here on any arm with dormant slots.
        device: Target device; CUDA by default.

    Returns:
        Mapping of team name to a loaded policy in ``eval()`` mode.

    Raises:
        MissingCheckpointError: The run has no saved weights.
        RunConfigError: A team recorded in :data:`TEAMS` is absent from the
            payload, or its weights were trained on a different observation or
            state width. See :func:`_check_widths`.
    """
    directory = Path(run_dir)
    payload = load_checkpoint(directory)
    if num_agents is None:
        num_agents = resolve_roster_size(directory)
    ppo = resolve_ppo_config(directory)
    device = device or default_device()

    # This build's width for this run's roster, never the payload's. A recorded
    # state_dim that disagrees with it is exactly the mismatch to refuse, so
    # trusting the payload here would build a network that loads the stale weights
    # cleanly and then be fed a state of a different width by the arena.
    state_dim = global_state_dim(num_agents)
    # Every team's tensor widths are validated before anything is built, and before
    # the recorded state width below.
    for team in TEAMS:
        entry = payload["teams"].get(team)
        if entry is None:
            raise RunConfigError(f"{directory / CHECKPOINT_NAME} has no '{team}' team.")
        _check_widths(directory, team, entry["policy"], state_dim)
    # Checked AFTER the per-team tensor widths, and the ordering is a choice rather
    # than an accident. Milestone 9 widened the observation and the centralized state
    # in the same commit, so every pre-Milestone-9 checkpoint now fails both tests at
    # once and only the first message is ever seen. The observation width is the more
    # informative of the two -- it names the actor's own input, which is what a reader
    # is trying to load -- so it is reported first, and
    # ``test_every_milestone_5_checkpoint_is_now_refused_by_name`` is what pins that.
    recorded = payload.get("state_dim")
    if recorded is not None and int(recorded) != state_dim:
        raise RunConfigError(
            f"{directory / CHECKPOINT_NAME} records a {int(recorded)}-wide "
            f"centralized state over {num_agents} agents; this build builds "
            f"{state_dim}. Milestone 3c added health to every roster slot and "
            f"Milestone 9 added sex and gestation, so pre-3c and pre-9 weights alike "
            f"cannot be read in today's arena. Re-train the config in that run's "
            f"{SUMMARY_NAME}, or pass --random."
        )
    policies: dict[str, ActorCritic] = {}
    for team in TEAMS:
        entry = payload["teams"][team]
        policy = ActorCritic(
            obs_dim=OBS_DIM,
            state_dim=state_dim,
            action_dim=ACTION_DIM,
            hidden_dim=ppo.hidden_dim,
            log_std_init=ppo.log_std_init,
            device=device,
        )
        policy.load_state_dict(entry["policy"])
        policy.eval()
        policies[team] = policy
    return policies


def trained_teams(run_dir: str | Path) -> dict[str, bool]:
    """Return which teams were trainable in the run, keyed by team name.

    The viewer states this on screen. A frozen team's weights are its random
    initialization, and calling that "trained" is the confusion this whole
    milestone is trying to avoid.
    """
    payload = load_checkpoint(run_dir)
    return {
        team: bool(entry.get("trainable", False))
        for team, entry in payload["teams"].items()
    }
