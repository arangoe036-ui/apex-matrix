# Results

What came out of the Apex Matrix testbed. Every figure below carries its sample size, its control, and
its per-seed spread where one exists.

**Three conventions govern everything here.** Event counts appear beside every ratio, because a rate
with no denominator is not a result. Per-seed values are always given: three seeds cannot support
significance testing, so direction agreement plus measured spread is the strongest honest claim.
And every mechanism was verified to have actually reached the learner *before* its result was read —
a mechanism the policy cannot perceive has not been tested.

---

## 1. Learning is real, and the control is provably inert

A rising reward curve in a two-sided arms race proves nothing. If both sides improve, reward stays
flat; if one side collapses, the other's curve rises for the wrong reason. So each side was trained
against a **frozen** opponent, and a third run was added with the learning rate set to zero.

| experiment | untrained | trained | change | seeds improving |
|---|---|---|---|---|
| Predators vs frozen Prey | 7.441 ± 0.503 | 13.921 ± 1.472 | **+6.480 ± 1.354** | **3 of 3** |
| Prey vs frozen Predators | 11.529 ± 0.161 | 13.553 ± 0.151 | +1.822 ± 0.111 | 3 of 3 |
| control, `lr = 0` | 7.441 ± 0.503 | 7.005 ± 0.563 | −0.436 ± 0.524 | **0 of 3** |

The control is not merely flat — it is inert by construction and verified so: policy entropy is
bit-identical across all 240 recorded rows and the PPO clip fraction is exactly 0 in 240 of 240. Its
spread is therefore the protocol's measured noise floor, and the predator effect is about **12× that
floor**.

Behaviour was checked as well as reward: captures per episode 1.19 → 5.09, prey grazing 2.63 → 10.83
of 12 food nodes.

**One caveat worth stating.** The predator row's *paired* standard error (1.310) is larger than either
marginal (1.271, 0.697) — pairing bought nothing here, and the marginal figure understates the
uncertainty. The control's spread rests on n = 3, two degrees of freedom. Quote the ratio of effect to
noise floor, not a percentage improvement.

## 2. Ten mechanisms built to produce pack hunting. All ten falsified.

This is the largest body of work in the project, and it is **not ten failures** — it is ten
mechanisms, each measured against its own control, nine of which were independently verified to have
reached the learner before the result was read.

**The discriminator, fixed before any run.** `killers/kill (cyc)` is the mean number of Predators that
damaged a victim **within one strike cycle** of its death — a genuine co-attack, not a sequential
wounding minutes later. Each arm has its own **chance floor**: the value a uniform-random policy
produces on the same layouts. "Above 1.0" is therefore meaningless; "above its own floor by a margin
the seeds agree on" is the test. Encirclement — mean angular separation of Predator pairs sharing one
prey inside 25 m — is the second clause, and it fires even when nobody lands a hit.

| # | mechanism | what it changed | outcome |
|---|---|---|---|
| 1 | **Proximity reward** | pays a Predator for standing near allies near shared prey | Nothing moved, at any price. The reward fired on 23.6% of steps and paid 13.3% of a trained Predator's return — it paid trained policies and uniform noise alike. Coefficient now 0.0, retained as a control |
| 2 | **Damage sharing** | kills take ~2 strikes; reward and kill energy split by damage dealt | **Failed the perception check.** Conclusion withdrawn — see below |
| 3 | **Visible wounds** | observation widened so a Predator sees a *neighbour's* health | 1.067 against a floor of 1.0 on 73 kills. **93% of kills are one Predator working alone** |
| 4 | **Priced swing** | a strike costs energy whether it hits or misses | Firing at nothing fell 0.347 → 0.236 at price 0.9, 3 of 3 seeds, 5.3 clustered standard errors. Predators stopped wasting strikes. **No packing** |
| 5 | **More time** | up to 3× the decisions, per-episode energy task held constant | **Coordination got worse** — see §3 |
| 6 | **Chase asymmetry** | Prey top speed set 1.25× the Predators' | 1.056 against a 1.033 floor on 71 victims, seeds disagreeing, while kill rate barely moved. Solo hunting never stopped working |
| 7 | **Hiding** | a still Prey drops out of raycasts beyond 10 m | 1.034 against a 1.033 floor on 59 victims — one part in a thousand. Predators **spread out** (34.3 → 37.5 m against a 34.5 m control), the opposite of converging |
| 8 | **Readable teammate motion** | two fields per neighbour: velocity toward and across you | 1.069 → 1.065 and 1.056 → **1.027** on 77 and 73 victims — *below its own floor*. Encirclement fell below control on both arenas (71.89 and 71.85 controls) |
| 9 | **Undivided carcass credit** | every contributor paid a whole kill, not a share | The only mechanism whose premise was verified true in advance: 2.00× at the margin, realised as 1.104× and 1.194× actual income on the same kills. Joint share **fell**. Predators took the money by killing more, alone — 2.140 → 2.583 kills per 200 steps |
| 10 | **Individual identity** | an 8-wide "which of the four am I" tag | Fired harder than any channel measured except health. **Differentiation appeared; coordination did not** — see §3 |

![Ten coordination mechanisms against their own chance floors](assets/coordination-arms.png)

*Rendered from `results/coordination_arms.json` by `python -m scripts.plot_coordination_arms`
(`pip install -e ".[viz]"`). Four mechanisms appear without markers because they were measured on a
different discriminator, or — in mechanism 2's case — because the conclusion is withdrawn. Leaving
them out would make the figure tidier and misrepresent the work.*

**No arm clears its own chance floor by a margin any seed agrees on.** Every arm cleared a 20-victim
gate, so none of this is a ratio with an empty denominator. Across the speed and hiding arms the kill
*rate* fell as intended while the joint share did not move — which is the discriminator's own
definition of unsupported: **solo hunting got harder and nothing replaced it.**

### Mechanism 2 is why the perception check exists

Damage-based capture was built and verified hard — mutation-tested at 21 of 22 injected faults caught,
the capture-split invariant unbreakable. Then the *observation* was measured directly. A Prey dropped
from 100 health to 1, three metres dead ahead of a Predator:

```
predator_0..3   max |obs delta| = 0.0000
prey_0          max |obs delta| = 0.9900
centralized state              = 0.0000
```

Only the victim could perceive its own wound. **"Packs did not emerge" was therefore void** — a
statement about unobservable information, not about damage-based coordination — and that conclusion
is withdrawn in full rather than quietly dropped.

The upstream error was an architectural assumption that health was already in the observation. It was:
index 3 is an agent's *own* health, and a Predator needs the victim's. Mechanism 3 is the fix, and a
test now asserts a wound is visible to both a Predator and the critic.

The premise was also measured afterward and turned out to be empty: a lone hunter lands 2 strikes per
kill and each of a pair lands 1, so a pair earns **1.00× per predator per unit time** — exactly
neutral. The mechanism never had the incentive it was built to have.

### What was deliberately never tried

Recorded so nobody re-derives it. First: **a kill a lone Predator physically cannot complete.** There
is no "N predators required" gate anywhere, so a pack's advantage is always a rate and never a
possibility. Second: **a hiding rule that closes both sensory channels.** The neighbour-density block
still reports the four nearest enemies at any range and through obstacles, so a concealed Prey is
never actually hidden.

## 3. The two results worth more than the headline

### Identity produced a division of labour, and the division of labour produced no cooperation

All four Predators run **one shared network**, so identical policies in identical situations do
identical things and cannot hold complementary roles at the same moment. That was measured, not
argued: swap two Predators' entire physical state and, before the identity channel existed, **zero**
of the observer's 136 observation floats changed. A chaser and a blocker were not merely unlearned —
they were **unrepresentable**.

Adding an identity tag gave the shared network something to condition on, and the slots **did**
differentiate, in who pulls the trigger. Read per seed against a control at matched sample size, the
slot's share of variance in per-slot strike rate is 0.1799 / 0.0974 / 0.2449 and 0.0772 / 0.5361 /
0.1844, against a control's largest draw of 0.1258 — **2 of 3 seeds above on both arms, 0 of 3 on
either frozen baseline.** It rests on 16–44 pair-observations per seed, so it is a direction, not a
magnitude.

**And no pack came out of it.** `killers/kill (cyc)` reads 1.0250 on 40 victims and 1.0638 on 47
against a 1.033 floor. Encirclement gaps sit inside the control's own five-draw range.

They *can* behave differently, they *did* behave differently, and specialisation was not the missing
ingredient.

> **A methodological note, because this section corrects an earlier version of itself.** The first
> analysis reported *no* differentiation, from a statistic pooled across three seeds. Three seeds are
> three independently trained policies, and nothing makes slot 2 the blocker in all of them — pooling
> pushes a between-slot difference into the within-slot term and averages the roles away. A
> hand-written, perfectly specialised chaser/blocker policy, run three times with the slot-to-role map
> permuted, reads **0.9997 per seed and 0.1096 pooled**. The real arms have the same shape: 0.1799 /
> 0.0974 / 0.2449 per seed pooling to **0.0088**. The claim that the pooled figure was a conservative
> lower bound is withdrawn — it is attenuated toward the null and bounds nothing. A test now pins the
> property directly.

### More time made coordination *worse*

Hold the energy task constant at 90 energy per episode and triple the number of decisions. If
Predators simply needed longer to organise, this is where it shows.

- `killers/kill (cyc)` across 200 / 300 / 400 / 600 decision steps: **1.0685 → 1.0299 → 1.0196 →
  1.0155.** Unanimously down, clearing the spread test in two comparisons.
- Share of kills taken by two or more Predators inside one strike cycle: **0.068 → 0.030 → 0.020 →
  0.016**, and at 600 steps indistinguishable from its own random control (0.025).
- As integers, and they are small: **5 of 73 · 2 of 67 · 1 of 51 · 2 of 129**, against the control's
  1 of 40. One more co-attacked kill would move the trained figure by 0.0078 — so the honest reading
  is *no excess over chance*, not *below chance*.

**This is the only unanimous, spread-clearing movement on the coordination metric anywhere in the
project, and it points the wrong way.**

**The largest residual, stated plainly:** the Prey received the extra time too, and Prey mortality per
unit time improves substantially — total Prey deaths per 200 decision steps fall 4.778 → 1.844, of
which starvation falls 2.756 → 0.733, because the Prey roster is fixed while food throughput scales
with the episode. *"Predators had the time and did not use it to coordinate"* and *"the target set got
easier to survive in, which changes what coordination is worth"* are **not separated by anything
measured here.**

## 4. Reproduction, and an ecosystem that does not sustain itself

Sex, mating, gestation and birth were added, making population a state variable. The architecture held
at no cost: a birth activates a dormant roster row rather than growing an array, so observation and
critic widths are fixed from the first reset.

**The ecosystem does not sustain itself.** Population at end over population at start — the project's
own definition of thriving — is **0.336 / 0.231 / 0.372** and **0.397 / 0.297 / 0.231** across two
reproduction arms, against a random control's 0.031 / 0.039 / 0.031. It falls to **23–40% of starting
size, on every seed of both arms.** Failed births are identically 0.00 in all twelve cells, so the
roster cap was never once pressed — this is not a population hitting a ceiling.

**A second generation is reached; a third never is.** At 400 decision steps with every per-second
metabolic rate halved, all six arm-seeds reach generation 2 on at least one held-out layout — 6 of 6
on the Prey side, 2 of 6 on the Predator side. Second-generation births number 2 / 1 / 1 and 2 / 3 / 2
events over 30 layouts each. *A population that loses 54–74% of itself while producing about one
grandchild per thirty episodes is not sustaining.*

**Does it survive one simulated year? No.** Twelve checkpoints replayed with the episode cap set to
one biological year on the wolf anchor:

- **0 of 360 trained episodes reached 4,884 decision steps.**
- Longest single episode: **1,201** steps = 6.416 starvation-times = 89.8 wolf-days.
- Arm-seed medians: 285–490 steps = 1.52–2.62 starvation-times = 21.3–36.6 wolf-days. **Best is 10.0%
  of a year.**
- **Predators go extinct before Prey in 338 of 360 episodes** — predator supply is the binding
  constraint, observed rather than assumed.

The shortfall is structural, not a tuning gap. A prediction was recorded *before* the run so the
measurement could contradict it, and it did — in the direction that makes the prediction look
generous. Three separate denominators are reported and must not be multiplied into one headline: a
supply failure (Prey ever alive 8.33–8.90 against 22–31 predicted), a capture failure (Predators
convert only 12.7%–40.9% of the Prey that exist), and the end-to-end composite.

**This is a finding, not a bug. The food economy was deliberately not tuned to reach a year** — that
would be tuning a coefficient until a curve rises, then reporting the curve.

## 5. Biological Time

A simulation tick means nothing to a reader. This converts it into something a person can feel,
anchored on the one quantity the arena already defines: **how long an animal survives without eating.**

```
resting net drain =  base_drain 8.0 - rest_regen 1.5  =  6.5 energy/s
t_starve          =  100/6.5  +  100/30               =  18.718 s  =  187.2 decision steps
1 biological year =  365.25 days / t_real  x  t_starve
```

`t_starve` is the slowest possible death — never eating, resting as much as possible — which is what
starvation resistance means biologically. The middle term is **scale-free**: a biological year is
simply how many starvation-times fit into a year.

| anchor | real starvation limit | one year in starvation-times | one year in decision steps |
|---|---|---|---|
| **Wolf** (predator) | 14 days | 26.089 | **4,884** |
| **Hare** (prey) | 4 days | 91.313 | **17,092** |

**Both anchors are ethological inputs, not findings.** State the anchor beside every calendar claim.
Starvation-times is the honest primary unit; days are derived from an assumption.

The shipped 20-second episode is **1.0685 starvation-times = 15.0 wolf-days**. So every result in this
document describes about **two biological weeks**. Restated in those units, §4's collapse reads: *the
population loses 60 to 77 per cent of its number in roughly a fortnight of biological time.*

**A structural result derived before the compute was spent, and it held.** Lengthening the episode by
slowing metabolism cannot buy biological time. Scaling the drain alone stretches the starvation clock
*faster* than it stretches the episode, so the fraction of a year covered **falls** — 4.1% at 20 s,
2.5% at 40 s, and 0% at the 63.3 s ceiling where resting becomes survival and the config refuses
itself. Scaling every per-second rate uniformly is exactly clock-neutral: the 400-step arm is 40 s
against its own 37.436 s clock, the *same* 1.0685 starvation-times as the shipped episode.

## 6. Performance

The environment was rebuilt from one Python object per animal into **structure-of-arrays** form: one
array of all positions, one of all energies, every update a single array operation over the whole
population.

- **~3.7× faster at 96 animals**, like-for-like: 206 → 770 decision-steps/sec, both revisions
  replaying an identical population trajectory.
- **The ratio is not the point; the shape of the curve is.** Work per second went from flat-or-
  declining as population grew (23.5k → 25.4k → 19.8k agent-steps/sec at 12 → 48 → 96 animals) to
  **rising 2.3× with population** (35.7k → 77.4k → 83.2k). Adding animals used to buy nothing. Now it
  does.
- **Never quote an absolute rate without its window.** The same question returns four honest,
  non-interchangeable figures at 96 agents depending on the measurement window — 770 (canonical), 938
  (window shifted later, fewer animals alive), ~620–740 (roster held near-full). Trial spread is
  about ±15%.
- **The 1,000 steps/sec target at 96 animals is NOT met and is documented as unmet.** A gate that once
  read PASS at 1,051/sec was reversed to FAIL when its harness was found to be measuring a *shrinking*
  roster. The regression test that guards it sits at a deliberately low floor of 400 — not lowered to
  a number that would pass, and not to be raised to make it pass either.

## 7. Known defect: two observation code paths disagree

The environment computes each animal's view two ways — a readable reference implementation, one animal
at a time, and a batched implementation doing the whole population in one array operation. They are
supposed to agree. **They do not.**

Measured over ~5.5 million beam-agent comparisons:

| observation block | 12 agents | 96 agents |
|---|---|---|
| density (nearby-agent counts) | 0.00e+00 | 0.00e+00 |
| self state | 5.96e-08 | 5.96e-08 |
| ray distance — p50 / p99 / max | 2.3e-06 / 1.7e-05 / 7.7e-05 | 9.9e-06 / 8.5e-05 / **4.51e-04** |

The cause is a 1-ulp difference in beam direction, amplified where a square root's derivative
diverges. Normalised by the 60 m max ray range, the largest disagreement is **27.1 mm** — 0.5% of a
strike range. Physically it is nothing.

**The two paths also disagree categorically**, which no tolerance addresses: the entity-type field is
exactly 0.0 or 1.0, and 8 beam-agent cases in 5.5M at 96 agents have one path seeing grass where the
other sees nothing.

**The operational consequence is the part usually dropped, and it changed how an experiment was run.**
Because the divergence is sensitive to thread configuration, the twelve arm-conditions of the
reproduction measurement were all run with **thread configuration frozen**, so no arm could differ
from another for a reason unrelated to its treatment.

The defect is real, understood, and **unfixed**.

## 8. What is still open

- **The observation divergence in §7.** Understood, bounded, not repaired.
- **The mechanism behind the trained-vs-random reproduction gap is unresolved** and stays that way;
  the reward is measurably *not* the cause.
- **No interactive viewer window has ever been opened.** Every frame this project has produced came
  through the offscreen render path. The live display path — window creation, event pump, frame
  clock — is unexercised code.
- **The 1,000 steps/sec throughput target is unmet**, at 770.
