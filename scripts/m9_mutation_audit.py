"""Break each of Milestone 9's new behaviours on purpose, and check a test notices.

A green suite is evidence of nothing until it has been made to fail on
purpose. Every assertion Milestone 9 added is verified here by
the mutation it is supposed to catch, and the verification is a committed command rather
than a claim in a report.

The machinery -- :class:`~scripts.m7_mutation_audit.Mutation`, the apply/restore
sequence, the byte-for-byte revert in a ``finally`` block -- is Milestone 7's and is
imported rather than copied. What is new here is the list, and the entries fall into
three groups that this milestone could most easily have got silently wrong:

* **The retired arena.** Reproduction had to leave the pre-Milestone-9 arena
  bit-identical, and there are three separate ways to break that invisibly: draw the
  sexes before the layout, sample a spawn position for a dormant row, or let the
  pregnancy multiplier be anything other than exactly 1.0 when nobody is pregnant. Each
  of the three is mutated here, and each is caught by a hash over a whole episode.
* **The observation.** Milestone 3b was voided because a mechanic's state was absent
  from the observation, so a builder that writes a constant into the sex field, or
  writes the sex field over the health field, or forgets one of the two paths, is
  sabotage worth checking. So is the pregnancy flag, whose absence is what would make a
  female unable to perceive her own condition.
* **The slot discipline.** A dormant row that is not emptied, a recycled slot, a birth
  that grows the roster instead of failing, and a refusal breakdown that double-counts.
  These are the ones whose failure mode is a plausible number rather than a crash.

``SURVIVED`` in the output is a failing audit: the sabotage was invisible to the suite,
which is the same thing as the behaviour being untested.

Run: ``python -m scripts.m9_mutation_audit``
"""

from __future__ import annotations

import sys

from scripts.m7_mutation_audit import Mutation, main

OBSERVATION = "src/envs/observation.py"
CORE = "src/envs/core_env.py"
REWARDS = "src/envs/rewards.py"
LOADER = "src/visualization/run_loader.py"
PROBE = "scripts/viewer_behaviour_probe.py"
M9 = "tests/test_m9_reproduction.py"
ENV = "tests/test_environment.py"

FROZEN_TEST = (
    M9 + "::test_reproduction_disabled_reproduces_the_frozen_pre_milestone_9_episode"
)
NEIGHBOUR_SEX_TEST = (
    M9 + "::test_a_neighbour_sex_is_observable_or_a_mate_cannot_be_told_from_a_rival"
)
OWN_STATE_TEST = M9 + "::test_own_sex_and_own_pregnancy_are_observable_to_their_owner"
PARITY_TEST = M9 + "::test_the_two_observation_paths_agree_on_the_reproduction_channels"
TIE_TEST = M9 + "::test_both_paths_break_an_exact_distance_tie_the_same_way"
SATURATION_TEST = M9 + "::test_no_reproduction_channel_saturates_in_a_real_rollout"
DORMANT_TEST = M9 + "::test_a_dormant_slot_is_indistinguishable_from_a_dead_one"
NEWBORN_TEST = M9 + "::test_a_newborn_is_indistinguishable_from_a_spawned_agent"
FULL_ROSTER_TEST = M9 + "::test_a_birth_into_a_full_roster_fails_cleanly"
RECYCLE_TEST = M9 + "::test_a_slot_is_never_recycled_within_an_episode"
GESTATION_TEST = M9 + "::test_gestation_lasts_exactly_the_configured_number_of_steps"
ENERGY_TEST = M9 + "::test_a_birth_moves_energy_and_never_creates_it"
CLASSIFY_TEST = M9 + "::test_every_mating_attempt_is_classified_exactly_once"
SPEED_TEST = M9 + "::test_the_pregnancy_penalty_scales_thrust_and_not_only_the_ceiling"
CREDIT_TEST = (
    M9 + "::test_a_birth_is_counted_at_every_setting_and_paid_only_when_credited"
)
SIRE_TEST = M9 + "::test_a_dead_sire_is_not_paid_and_the_mother_still_is"
JOINING_TEST = M9 + "::test_a_newborn_joins_the_roster_without_acting_on_its_birth_step"
TRAINER_TEST = M9 + "::test_the_trainer_runs_a_reproduction_arena_end_to_end"
IDENTITY_TEST = M9 + "::test_the_identity_one_hot_cannot_encode_a_reproduction_roster"
COUNTERS_TEST = M9 + "::test_the_reproduction_counters_reset_with_the_episode"
DEFAULTS_TEST = M9 + "::test_the_absent_reproduction_block_is_the_pre_milestone_9_arena"
LAYOUT_INVARIANCE_TEST = M9 + "::test_a_dormant_roster_does_not_move_the_seeded_layout"
CRITIC_TEST = M9 + "::test_the_critic_can_represent_sex_and_a_pregnancy"
POISON_TEST = M9 + "::test_a_newborn_does_not_inherit_a_poisoned_dormant_row"
DEAD_MOTHER_TEST = M9 + "::test_a_mother_who_dies_mid_gestation_delivers_nothing"
DEAD_SIRE_TEST = M9 + "::test_a_sire_who_dies_inside_the_birth_step_is_not_paid"
CONTENTION_TEST = M9 + "::test_two_females_cannot_claim_one_male_on_the_same_step"
LAYOUT_TEST = ENV + "::test_observation_block_widths_sum_to_the_vector_length"
# Added later than the block above. Five of these survived the WHOLE suite --
# not one file's worth of it -- so each was a behaviour the milestone shipped untested.
ROSTER_WIDTH_TEST = M9 + "::test_a_milestone_9_checkpoint_loads_at_its_own_roster_width"
GENERATIONS_TEST = (
    M9 + "::test_the_generations_metric_counts_the_born_and_not_the_spawned"
)
PARTICIPANT_TEST = M9 + "::test_a_newborn_is_a_participant_on_its_own_birth_step"
ATTRIBUTION_TEST = M9 + "::test_a_refusal_is_attributed_to_the_one_predicate_that_binds"
RIVAL_TEST = (
    M9 + "::test_a_cooldown_refusal_is_not_reported_as_energy_after_a_rival_mated"
)

# The line appears in both reward functions, so the anchor reaches the line above it to
# name the Prey one -- which is the team a birth is measured on in these tests.
PREY_PAYOUT = (
    "    reward = PREY_SURVIVAL_REWARD",
    "    reward += OFFSPRING_REWARD * events.offspring_credit",
)
# And the Predator one, which is the half nothing reached: the credit test anchored to
# the Prey line only, so zeroing this left 376 tests passing while Predator births --
# real on these arms at 0.067-0.233 an episode -- silently paid nothing. The test is
# parametrised over both teams now, so both anchors are live.
PREDATOR_PAYOUT = (
    "    reward = CAPTURE_REWARD * events.capture_credit",
    "    reward += OFFSPRING_REWARD * events.offspring_credit",
)

MUTATIONS = (
    # --- The retired arena: three ways to break bit-identity invisibly ---------
    Mutation(
        "sexes are drawn before the layout, shifting every seeded arena",
        CORE,
        ("        obstacle_positions, obstacle_radii = self._spawn_obstacles()",),
        (
            "        self._rng.random(4)",
            "        obstacle_positions, obstacle_radii = self._spawn_obstacles()",
        ),
        (FROZEN_TEST,),
    ),
    Mutation(
        "a dormant row is sampled a spawn position, moving the food after it",
        CORE,
        ("        for row in np.flatnonzero(alive):",),
        ("        for row in range(count):",),
        (LAYOUT_INVARIANCE_TEST,),
    ),
    Mutation(
        "the pregnancy multiplier is not exactly one when nobody is pregnant",
        CORE,
        (
            "        return np.where(",
            "            self.world.pregnant, "
            "self.reproduction.pregnant_speed_scale, 1.0",
            "        ).astype(np.float32)",
        ),
        (
            "        return np.where(",
            "            self.world.pregnant,",
            "            self.reproduction.pregnant_speed_scale,",
            "            np.float32(1.0) - np.float32(1e-7),",
            "        ).astype(np.float32)",
        ),
        (FROZEN_TEST,),
    ),
    Mutation(
        "an absent reproduction block is not the retired arena",
        OBSERVATION,
        ("    enabled: bool = False",),
        ("    enabled: bool = True",),
        (DEFAULTS_TEST, FROZEN_TEST),
    ),
    # --- The observation: the Milestone 3b defect, in four costumes ------------
    Mutation(
        "the reference builder writes a constant into the neighbour sex field",
        OBSERVATION,
        ("    block[5:filled:NEIGHBOR_FIELDS] = sex[ranked]",),
        ("    block[5:filled:NEIGHBOR_FIELDS] = SEX_NONE",),
        (NEIGHBOUR_SEX_TEST, PARITY_TEST),
    ),
    Mutation(
        "the batched pass writes a constant into the neighbour sex field",
        OBSERVATION,
        ("        block[:, slots + 5] = np.where(finite, ranked_sex, SEX_NONE)",),
        ("        block[:, slots + 5] = SEX_NONE",),
        (PARITY_TEST, SATURATION_TEST),
    ),
    Mutation(
        "the neighbour sex field is written over the health field",
        OBSERVATION,
        ("    block[5:filled:NEIGHBOR_FIELDS] = sex[ranked]",),
        ("    block[2:filled:NEIGHBOR_FIELDS] = sex[ranked]",),
        (NEIGHBOUR_SEX_TEST, PARITY_TEST),
    ),
    Mutation(
        "an absent neighbour is advertised as a male one",
        OBSERVATION,
        ("SEX_NONE = 0.0",),
        ("SEX_NONE = -1.0",),
        (SATURATION_TEST,),
    ),
    Mutation(
        "a pregnant female cannot perceive that she is pregnant",
        OBSERVATION,
        ("    block[1] = 1.0 if agent.pregnant else 0.0",),
        ("    block[1] = 0.0",),
        (OWN_STATE_TEST, PARITY_TEST),
    ),
    Mutation(
        "gestation progress runs past 1.0 instead of pinning at it",
        OBSERVATION,
        (
            "    block[2] = min(agent.gestation / "
            "world.reproduction.gestation_steps, 1.0)",
        ),
        ("    block[2] = agent.gestation / world.reproduction.gestation_steps",),
        (OWN_STATE_TEST,),
    ),
    Mutation(
        "the reproduction block overlaps the identity one-hot",
        OBSERVATION,
        ("REPRO_START = IDENTITY_START + IDENTITY_DIM",),
        ("REPRO_START = IDENTITY_START + IDENTITY_DIM - 1",),
        (LAYOUT_TEST, OWN_STATE_TEST),
    ),
    Mutation(
        "the two paths break an exact distance tie differently",
        OBSERVATION,
        ('    ranked = np.argsort(distances, kind="stable")[:NEIGHBORS_PER_TEAM]',),
        ('    ranked = np.argsort(distances, kind="quicksort")[:NEIGHBORS_PER_TEAM]',),
        (TIE_TEST, PARITY_TEST),
    ),
    Mutation(
        "the critic is blind to sex and gestation",
        OBSERVATION,
        ("        block[:, 7] = world.sex",),
        ("        block[:, 7] = 0.0",),
        (CRITIC_TEST,),
    ),
)

SLOT_MUTATIONS = (
    # --- Slot discipline: the group whose failures are plausible numbers -------
    Mutation(
        "a dormant row keeps full health, so the critic can tell it from a corpse",
        OBSERVATION,
        ("        empty = ~self.alive", "        self.health[empty] = 0.0"),
        (
            "        empty = ~self.alive",
            "        self.health[empty] = self.health[empty]",
        ),
        (DORMANT_TEST,),
    ),
    Mutation(
        "a dead row is written differently from a dormant one",
        OBSERVATION,
        ("        block[~alive, 7:9] = 0.0",),
        ("        block[~alive, 7:8] = block[~alive, 7:8]",),
        (DORMANT_TEST,),
    ),
    Mutation(
        "a dead agent's slot is recycled by the next birth",
        CORE,
        ("            free = roster[world.dormant[roster]]",),
        ("            free = roster[~world.alive[roster]]",),
        (RECYCLE_TEST,),
    ),
    Mutation(
        "a birth into a full roster empties the mother instead of failing",
        CORE,
        (
            "            if not free.size:",
            "                counters.failed_births += 1",
        ),
        (
            "            if not free.size:",
            "                world.pregnant[mother] = False",
            "                counters.failed_births += 1",
        ),
        (FULL_ROSTER_TEST,),
    ),
    Mutation(
        "a failed birth is not counted",
        CORE,
        (
            "            if not free.size:",
            "                counters.failed_births += 1",
        ),
        (
            "            if not free.size:",
            "                counters.failed_births += 0",
        ),
        (FULL_ROSTER_TEST,),
    ),
    Mutation(
        "a newborn inherits the dormant row's stale damage attribution",
        CORE,
        (
            "        world.damage_dealt[child, :] = 0.0",
            "        world.damage_dealt[:, child] = 0.0",
        ),
        (
            "        world.damage_dealt[child, :] += 0.0",
            "        world.damage_dealt[:, child] += 0.0",
        ),
        (POISON_TEST,),
    ),
    Mutation(
        "a newborn starts on a spent strike-recency counter",
        CORE,
        ("        world.steps_since_struck[child] = NEVER_STRUCK",),
        ("        world.steps_since_struck[child] = 0",),
        (NEWBORN_TEST,),
    ),
    Mutation(
        "a newborn is given a full stomach rather than what its parents paid",
        CORE,
        ("        world.energy[child] = repro.newborn_energy",),
        ("        world.energy[child] = MAX_ENERGY",),
        (NEWBORN_TEST,),
    ),
    Mutation(
        "gestation never advances, so no birth ever completes",
        CORE,
        ("        world.gestation += world.pregnant",),
        ("        world.gestation += 0",),
        (GESTATION_TEST,),
    ),
)

READY = (
    "            world.alive & world.pregnant "
    "& (world.gestation >= repro.gestation_steps)"
)

SLOT_MUTATIONS = SLOT_MUTATIONS + (
    Mutation(
        "gestation completes one step early",
        CORE,
        (READY,),
        (READY.replace("gestation_steps", "gestation_steps - 1"),),
        (GESTATION_TEST,),
    ),
    Mutation(
        "a dead mother gives birth",
        CORE,
        (READY,),
        ("            world.pregnant & (world.gestation >= repro.gestation_steps)",),
        (DEAD_MOTHER_TEST,),
    ),
    Mutation(
        "mating is free, so a birth creates energy",
        CORE,
        (
            "        world.energy[female] -= repro.mating_energy_cost",
            "        world.energy[male] -= repro.mating_energy_cost",
        ),
        ("        world.energy[female] -= 0.0", "        world.energy[male] -= 0.0"),
        (ENERGY_TEST,),
    ),
    Mutation(
        "a birth is not counted when the reward is switched off",
        CORE,
        ("                events[mother_id].births += 1",),
        ("                events[mother_id].births += repro.offspring_credit",),
        (CREDIT_TEST,),
    ),
    Mutation(
        "the offspring reward is paid whether or not the arm credits it",
        CORE,
        ("            if not repro.offspring_credit:",),
        ("            if False:",),
        (CREDIT_TEST,),
    ),
    Mutation(
        "a dead sire is paid a reward that lands on a row outside the episode",
        CORE,
        ("                if parent < 0 or not bool(world.alive[parent]):",),
        ("                if parent < 0:",),
        (DEAD_SIRE_TEST,),
    ),
    Mutation(
        "the offspring reward is never paid at all",
        REWARDS,
        PREY_PAYOUT,
        (
            "    reward = PREY_SURVIVAL_REWARD",
            "    reward += 0.0 * events.offspring_credit",
        ),
        (CREDIT_TEST,),
    ),
    Mutation(
        "an already-pregnant female is counted as two refusals",
        CORE,
        (
            "        if bool(world.pregnant[female]):",
            "            counters.refused_pregnant += 1",
            "            return",
        ),
        (
            "        if bool(world.pregnant[female]):",
            "            counters.refused_pregnant += 1",
        ),
        (CLASSIFY_TEST,),
    ),
    Mutation(
        "a female whose partner was taken is dropped from the breakdown",
        CORE,
        ("                    counters.refused_taken += 1",),
        ("                    counters.refused_taken += 0",),
        (CONTENTION_TEST, CLASSIFY_TEST),
    ),
    Mutation(
        "one male fathers every offspring on the same step",
        CORE,
        ("                claimed.add(partner)",),
        ("                claimed.clear()",),
        (CONTENTION_TEST,),
    ),
)

CAP = (
    "            np.where(sprinting, world.sprint_speed, world.max_speed) "
    "* wound * carrying",
)

SLOT_MUTATIONS = SLOT_MUTATIONS + (
    Mutation(
        "pregnancy scales only the speed ceiling, which barely binds",
        CORE,
        ("        thrust = commanded[:, 0] * thrust_authority * wound * carrying",),
        ("        thrust = commanded[:, 0] * thrust_authority * wound",),
        (SPEED_TEST,),
    ),
    Mutation(
        "pregnancy leaves the speed ceiling alone",
        CORE,
        CAP,
        (
            "            np.where(sprinting, world.sprint_speed, world.max_speed) "
            "* wound",
        ),
        (SPEED_TEST,),
    ),
    Mutation(
        "a newborn gets no observation, so the next step cannot act for it",
        CORE,
        ("        joining = [] if truncated else newborns",),
        ("        joining = []",),
        (JOINING_TEST, NEWBORN_TEST),
    ),
    Mutation(
        "a newborn joins on the truncation step and runs the arena past max_cycles",
        CORE,
        ("        joining = [] if truncated else newborns",),
        ("        joining = newborns",),
        (JOINING_TEST,),
    ),
    Mutation(
        "the reproduction counters survive the reset and accumulate across episodes",
        CORE,
        (
            "        del options  # No reset options are defined for Milestone 1.",
            "        self.reproduction_counters = ReproductionCounters()",
        ),
        ("        del options  # No reset options are defined for Milestone 1.",),
        (COUNTERS_TEST,),
    ),
    Mutation(
        "a roster too large for the identity one-hot is accepted",
        OBSERVATION,
        ("                if rows.size > IDENTITY_DIM:",),
        ("                if False:",),
        (IDENTITY_TEST,),
    ),
    Mutation(
        "the reproduction block never reaches the arena from the config",
        "src/algorithms/mappo.py",
        ("            reproduction=config.reproduction,",),
        ("            reproduction=None,",),
        (TRAINER_TEST,),
    ),
    Mutation(
        "the probe replays every arm with reproduction switched off",
        PROBE,
        ("        reproduction=resolve_reproduction_config(run),",),
        ("        reproduction=None,",),
        (M9 + "::test_the_probe_replays_each_arm_in_its_own_reproduction_setting",),
    ),
    Mutation(
        "an incomplete reproduction block is read as a pre-Milestone-9 run",
        LOADER,
        (
            "    absent = [",
            "        entry.name",
            "        for entry in fields(ReproductionConfig)",
            "        if entry.name not in reproduction",
            "    ]",
        ),
        ("    absent = []",),
        (M9 + "::test_an_incomplete_reproduction_block_is_refused",),
    ),
)

# --- Five that survived the WHOLE suite ---------------------------------------
#
# Every entry above was written before the milestone shipped and every one of them was
# caught. These five were found afterwards, by mutating the source against the full
# 376-test suite rather than against one file -- which is the difference that matters,
# because a per-file run would have missed all five. Each names a behaviour the
# milestone claimed in a docstring or a printed table and asserted nowhere.
SURVIVOR_MUTATIONS = (
    Mutation(
        "the replay tools read the live population where the roster belongs",
        LOADER,
        (
            "    return (",
            "        env.num_predators",
            "        + repro.extra_predator_slots",
            "        + env.num_prey",
            "        + repro.extra_prey_slots",
            "    )",
        ),
        ("    return env.num_predators + env.num_prey",),
        (ROSTER_WIDTH_TEST,),
    ),
    Mutation(
        "the Predator half of the offspring reward is never paid",
        REWARDS,
        PREDATOR_PAYOUT,
        (
            "    reward = CAPTURE_REWARD * events.capture_credit",
            "    reward += 0.0 * events.offspring_credit",
        ),
        (CREDIT_TEST,),
    ),
    Mutation(
        "the generations column counts the survivors that STARTED the episode",
        "src/algorithms/mappo.py",
        ("                np.count_nonzero(world.alive[rows] & ~world.spawned[rows])",),
        ("                np.count_nonzero(world.alive[rows] & world.spawned[rows])",),
        (GENERATIONS_TEST,),
    ),
    Mutation(
        "a newborn is placed at the origin instead of at its mother",
        CORE,
        ("        world.positions[child] = world.positions[mother]",),
        ("        world.positions[child] = 0.0",),
        (NEWBORN_TEST, TIE_TEST),
    ),
    Mutation(
        "matings are resolved before births, so a newborn cannot act on its birth step",
        CORE,
        (
            "        newborns = self._resolve_births(events)",
            "        self._resolve_matings(events)",
        ),
        (
            "        self._resolve_matings(events)",
            "        newborns = self._resolve_births(events)",
        ),
        (PARTICIPANT_TEST,),
    ),
    Mutation(
        "every non-pregnant refusal is reported as a cooldown",
        CORE,
        (
            "        if not bool(fed[female]) or not bool(fed[candidates].any()):",
            "            counters.refused_energy += 1",
            "            return",
        ),
        (
            "        if False:",
            "            counters.refused_energy += 1",
            "            return",
        ),
        # ``CLASSIFY_TEST`` is deliberately NOT listed: the collapse keeps the breakdown
        # summing to the attempts exactly and keeps two branches nonzero, so it stays
        # green. That is the finding, verified rather than assumed.
        (ATTRIBUTION_TEST,),
    ),
    # A sixth, outside that group: the attribution read energy LIVE inside the
    # contention loop while eligibility was decided from a snapshot taken before it. The
    # sum invariant held either way, so ``CLASSIFY_TEST`` could not see it.
    Mutation(
        "the refusal cause is read after an earlier mating has charged the male",
        CORE,
        (
            "                    self._count_refusal("
            "counters, female, males[in_range[local]], fed)",
        ),
        (
            "                    self._count_refusal(",
            "                        counters,",
            "                        female,",
            "                        males[in_range[local]],",
            "                        world.energy >= repro.mating_energy,",
            "                    )",
        ),
        (RIVAL_TEST,),
    ),
)

# --- The pregnancy-predation instrument and its control -----------------------
#
# The second condition is the whole point, so the two mutations to read first are the
# ones that make the control silently stop being a control: an override that never
# reaches the arena, and a block hand-built instead of resolved. Both are the M7 shape:
# a replay that completes, exits 0 and prints a table measured under the wrong rule --
# and neither would be caught by a test that compared the two conditions' blocks only
# with each other.
INSTRUMENT = "scripts/m9_pregnancy_predation.py"
CONTROL_TEST = (
    M9 + "::test_the_pregnancy_control_moves_the_speed_penalty_and_nothing_else"
)
READ_ORDER_TEST = M9 + "::test_the_pregnancy_flag_is_read_before_the_step_and_not_after"
UNDEFINED_TEST = M9 + "::test_the_pregnancy_ratio_is_nan_wherever_it_is_undefined"
BAND_TEST = M9 + "::test_the_pregnancy_band_is_held_out_from_every_training_band"
THREADS_TEST = M9 + "::test_the_tallies_file_refuses_a_mixed_torch_thread_count"

# The pre-step read, and the step it must precede. The mutation is a reordering rather
# than a deletion, which is the sabotage R5.2 names: the tally still fills, the table
# still prints, and only the attribution of each death changes.
READ_BEFORE = (
    "            rows = world.team_rows(PREY)",
    "            females = rows[world.sex[rows] == SEX_FEMALE]",
    "            carrying = {",
    "                int(row): bool(world.pregnant[row])",
    "                for row in females",
    "                if world.agent_ids[row] in live",
    "            }",
    '            tally["pregnant_steps"] += sum(carrying.values())',
    '            tally["other_steps"] += len(carrying) - sum(carrying.values())',
    "",
    "            observations, _, _, _, infos = env.step(actions)",
)
READ_AFTER = (READ_BEFORE[-1],) + READ_BEFORE[:-2]
# The ``else`` arm of the conditional that builds the override. A later fix turned this
# from a plain statement into a conditional expression, so the guard runs on both
# branches -- and the anchor had to move with it. The audit reported ANCHOR MISSED until
# it did, which is the runner working: a stale anchor is not a passing mutation.
REPLACE_CALL = (
    "        else replace(" "resolved, pregnant_speed_scale=pregnant_speed_scale)"
)
HAND_BUILT_CALL = (
    "        else replace("
    "ReproductionConfig(), pregnant_speed_scale=pregnant_speed_scale)"
)

PREGNANCY_MUTATIONS = (
    Mutation(
        "the control's speed override is resolved and then thrown away",
        INSTRUMENT,
        ("    return override",),
        ("    return resolved",),
        (CONTROL_TEST,),
    ),
    Mutation(
        "the control block is hand-built instead of resolved from the run",
        INSTRUMENT,
        (REPLACE_CALL,),
        (HAND_BUILT_CALL,),
        (CONTROL_TEST,),
    ),
    Mutation(
        "the condition's block never reaches the arena it is supposed to change",
        INSTRUMENT,
        ("    env.reproduction = block",),
        ("    env.reproduction = env.reproduction",),
        (CONTROL_TEST,),
    ),
    Mutation(
        "pregnancy is read AFTER the step, so a birth or a conception rewrites it",
        INSTRUMENT,
        READ_BEFORE,
        READ_AFTER,
        (READ_ORDER_TEST,),
    ),
    Mutation(
        "an undefined ratio is reported as zero rather than as no reading",
        INSTRUMENT,
        (
            "    if math.isnan(carrying) or math.isnan(other) or other == 0.0:",
            '        return float("nan")',
        ),
        (
            "    if math.isnan(carrying) or math.isnan(other) or other == 0.0:",
            "        return 0.0",
        ),
        (UNDEFINED_TEST,),
    ),
    Mutation(
        "the log-ratio interval drops the non-pregnant term of its standard error",
        INSTRUMENT,
        ("    spread = math.exp(z * math.sqrt(1.0 / carrying + 1.0 / other))",),
        ("    spread = math.exp(z * math.sqrt(1.0 / carrying))",),
        (UNDEFINED_TEST,),
    ),
    Mutation(
        "the replay band is moved onto the training layouts",
        INSTRUMENT,
        ("EVAL_SEED_BAND = 900_000",),
        ("EVAL_SEED_BAND = 100_000",),
        (BAND_TEST,),
    ),
    Mutation(
        "the pre-registered N is quietly lowered",
        INSTRUMENT,
        ("MEASUREMENT_EPISODES = 1_000",),
        ("MEASUREMENT_EPISODES = 100",),
        (BAND_TEST,),
    ),
    Mutation(
        "conditions measured at two torch thread counts are pooled anyway",
        INSTRUMENT,
        ("    assert len(set(threads.values())) == 1, (",),
        ("    assert True, (",),
        (THREADS_TEST,),
    ),
)

# --- The fence this instrument shipped without --------------------------------
#
# Thirteen sabotages of this instrument left 396 tests green when it first shipped. Each
# one is here now, and the two to read first are the ``CONDITIONS`` flip -- both
# conditions resolve the arm, which makes the control a second copy of the measurement
# and the ratio of ratios a number divided by itself -- and the starvation case, which
# would have reported the dominant death cause on these arms as predation.
CONDITIONS_TEST = M9 + "::test_the_two_pregnancy_conditions_are_not_the_same_condition"
MEASURE_ARENA_TEST = (
    M9 + "::test_the_arena_the_measurement_builds_carries_the_conditions_penalty"
)
MALE_TEST = M9 + "::test_a_male_prey_enters_neither_pregnancy_denominator"
STARVED_TEST = (
    M9 + "::test_a_starved_female_contributes_a_step_and_not_a_predation_death"
)
RESET_BAND_TEST = M9 + "::test_the_replay_resets_on_exactly_the_held_out_band"
ARITHMETIC_TEST = M9 + "::test_the_pregnancy_pooling_and_settling_arithmetic_is_exact"
CONTRAST_TEST = M9 + "::test_the_pregnancy_contrast_carries_its_own_interval_and_counts"
REPORT_TEST = (
    M9 + "::test_the_report_counts_directions_and_captures_its_own_thread_count"
)
ARMS_ON_DISK_TEST = (
    M9 + "::test_the_committed_arms_really_carry_the_shipped_speed_penalty"
)

# NOTE: ``MAIN_CONDITION_GUARD`` and the case that used it are gone. ``main``'s two
# CONDITIONS guards were later folded into one assertion on the shape triple, so the
# anchor matched **zero** times -- which the runner reports as ANCHOR MISSED and counts
# as a failure of this audit. **No coverage was lost:** "the report accepts a CONDITIONS
# of any shape at all", below, sabotages the surviving guard and is caught by the same
# ``CONDITIONS_TEST``, which now drives four disjoint shapes rather than two.
# ``test_every_mutation_anchor_matches_its_file_exactly_once`` is what would have caught
# the staleness the moment the two guards were folded together.

REMEDIATION_MUTATIONS = (
    Mutation(
        "both conditions resolve the arm, so the control is the measurement again",
        INSTRUMENT,
        ('    ("control", CONTROL_SPEED_SCALE),',),
        ('    ("control", None),',),
        (CONDITIONS_TEST,),
    ),
    Mutation(
        "the measurement drops the condition on its way to the arena",
        INSTRUMENT,
        ("    env = build_condition_env(run, pregnant_speed_scale)",),
        ("    env = build_condition_env(run, None)",),
        (MEASURE_ARENA_TEST,),
    ),
    Mutation(
        "male Prey are counted in the denominators too",
        INSTRUMENT,
        ("            females = rows[world.sex[rows] == SEX_FEMALE]",),
        ("            females = rows",),
        (MALE_TEST,),
    ),
    Mutation(
        "starvation is counted as predation, which is most deaths on these arms",
        INSTRUMENT,
        ('                if info is None or not info["captured"]:',),
        ("                if info is None:",),
        (STARVED_TEST,),
    ),
    Mutation(
        "the replay strides across the held-out band instead of walking it",
        INSTRUMENT,
        ("        observations, _ = env.reset(seed=EVAL_SEED_BAND + index)",),
        ("        observations, _ = env.reset(seed=EVAL_SEED_BAND + index * 2)",),
        (RESET_BAND_TEST,),
    ),
    Mutation(
        "pooling takes the largest arm instead of adding the counts",
        INSTRUMENT,
        (
            "    return {key: sum(tally[key] for tally in tallies) "
            "for key in COUNT_KEYS}",
        ),
        (
            "    return {key: max(tally[key] for tally in tallies) "
            "for key in COUNT_KEYS}",
        ),
        (ARITHMETIC_TEST,),
    ),
    Mutation(
        "the settling figure drops the 1.96 and reports a 68% requirement",
        INSTRUMENT,
        (
            "    standard_error = math.sqrt(1.0 / carrying + 1.0 / other)",
            "    return episodes * (z * standard_error / abs(math.log(centre))) ** 2",
        ),
        (
            "    standard_error = math.sqrt(1.0 / carrying + 1.0 / other)",
            "    return episodes * (standard_error / abs(math.log(centre))) ** 2",
        ),
        (ARITHMETIC_TEST,),
    ),
    Mutation(
        "the contrast interval uses one condition's counts, narrowing itself",
        INSTRUMENT,
        (
            "    spread = math.exp(1.96 * math.sqrt("
            "sum(1.0 / count for count in deaths)))",
        ),
        ("    spread = math.exp(1.96 * math.sqrt(sum(1.0 / c for c in deaths[:2])))",),
        (CONTRAST_TEST,),
    ),
    Mutation(
        "every arm is reported as agreeing on the direction",
        INSTRUMENT,
        ("        above = sum(ratio(tally) > 1.0 for tally in tallies)",),
        ("        above = len(tallies)",),
        (REPORT_TEST,),
    ),
    Mutation(
        "the stage split is dropped, hiding that Stage A does not clear 1",
        INSTRUMENT,
        ('    return groups + [("all six arms", _runs())]',),
        ('    return [("all six arms", _runs())]',),
        (REPORT_TEST,),
    ),
    Mutation(
        "the thread count is written from a literal instead of captured",
        INSTRUMENT,
        ('                "torch_num_threads": torch.get_num_threads(),',),
        ('                "torch_num_threads": 8,',),
        (REPORT_TEST,),
    ),
    Mutation(
        "every run resolves to the default block, so 0.7 is read off nothing",
        LOADER,
        ("    return _from_mapping(ReproductionConfig, reproduction)",),
        ("    return ReproductionConfig()",),
        (ARMS_ON_DISK_TEST,),
    ),
)

# --- Assertions that were left unfenced ---------------------------------------
#
# Three of these are the ones that mattered. The two settling-exponent cases were
# survived by the boundary fixed point, where ``1 ** k == 1`` hides every exponent. The
# resolver case is the one the deleted tautology could never have caught.
RESOLVER_TEST = (
    M9 + "::test_the_measured_condition_surfaces_whatever_the_resolver_returns"
)
OFF_BOUNDARY_TEST = M9 + "::test_the_settling_arithmetic_is_pinned_off_the_boundary"

CONDITION_SHAPE_GUARD = (
    "    assert shape == (2, 1, 1), (",
    '        "CONDITIONS must be TWO entries: one measured (None, the arm as "',
    '        "trained) and one control (a float override). It is "',
    '        f"{len(CONDITIONS)} entries with {shape[1]} resolving the arm and '
    '{shape[2]} "',
    '        f"overriding the penalty: {CONDITIONS}"',
    "    )",
)

REMEDIATION_33_MUTATIONS = (
    Mutation(
        "the settling exponent is dropped, halving every reported requirement",
        INSTRUMENT,
        (
            "    standard_error = math.sqrt(1.0 / carrying + 1.0 / other)",
            "    return episodes * (z * standard_error / abs(math.log(centre))) ** 2",
        ),
        (
            "    standard_error = math.sqrt(1.0 / carrying + 1.0 / other)",
            "    return episodes * (z * standard_error / abs(math.log(centre)))",
        ),
        (OFF_BOUNDARY_TEST,),
    ),
    Mutation(
        "the contrast settling figure loses its exponent the same way",
        INSTRUMENT,
        (
            "    standard_error = math.sqrt(sum(1.0 / count for count in deaths))",
            "    return episodes * (z * standard_error / abs(math.log(centre))) ** 2",
        ),
        (
            "    standard_error = math.sqrt(sum(1.0 / count for count in deaths))",
            "    return episodes * (z * standard_error / abs(math.log(centre)))",
        ),
        (OFF_BOUNDARY_TEST,),
    ),
    Mutation(
        "the measured condition substitutes the shipped default for the resolver",
        INSTRUMENT,
        ("    resolved = resolve_reproduction_config(run)",),
        ("    resolved = ReproductionConfig()",),
        (RESOLVER_TEST,),
    ),
    Mutation(
        "the report accepts a CONDITIONS of any shape at all",
        INSTRUMENT,
        CONDITION_SHAPE_GUARD,
        ("    assert True, (", '        f"{CONDITIONS}"', "    )"),
        (CONDITIONS_TEST,),
    ),
    Mutation(
        "the audit verdicts on the return code again, laundering unrelated failures",
        "scripts/m7_mutation_audit.py",
        ("    if named >= 1:", '        return "CAUGHT"'),
        ("    if returncode:", '        return "CAUGHT"'),
        ("tests/test_m9_reproduction.py::test_the_audit_verdicts_on_the_named_tests",),
    ),
)

MUTATIONS = (
    MUTATIONS
    + SLOT_MUTATIONS
    + SURVIVOR_MUTATIONS
    + PREGNANCY_MUTATIONS
    + REMEDIATION_MUTATIONS
    + REMEDIATION_33_MUTATIONS
)


if __name__ == "__main__":
    sys.exit(main(MUTATIONS))
