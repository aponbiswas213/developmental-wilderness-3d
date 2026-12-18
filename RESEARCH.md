# How Do Weighted Drives, Curiosity, and Memory Across Deaths Affect Survival Learning in a 3D Wilderness?

**Author:** Apon Biswas (Dalian University of Technology, Bioengineering)
**Project:** Developmental Wilderness 3D — an embodied reinforcement-learning
instrument for studying development-like learning
**Date:** 2026-12-19

## Abstract

We built a continuous 3D wilderness environment (200 m × 200 m heightfield
terrain, river, biomes, predators, real weather) in which an embodied agent
must learn to survive using only egocentric observations: five weighted
body drives (health, warmth, hydration, energy, rest), heading, slope,
weather senses, and a 16-ray semantic lidar. The agent is never given the
map or told it is code. Reward is weighted homeostatic drive reduction,
plus an optional count-based curiosity bonus; visit/danger memory can
persist across deaths ("lineage memory"). We trained PPO agents under four
ablation conditions (full, no-curiosity, no-lineage, single-drive reward),
5 seeds each, and evaluated on 20 held-out world seeds against a random
baseline. PPO agents learned to survive far better than chance: mean life length on
held-out worlds rose from 12.1 days (random) to 18.3-19.3 days across
conditions, and full-episode survival from 5% to 22-25% (full vs random,
Mann-Whitney p = 0.002). However, the three ablations were not
distinguishable from the full system at 5 seeds (paired differences
-0.5 to -1.0 days, all p > 0.4): at this training scale and environmental
difficulty, weighted drives, curiosity and lineage memory do not yet earn
measurable survival beyond a simpler reward. We report this null result
as the finding, and identify the harder regimes (cold climate, scarcer
resources, longer training, recurrent memory) where the components are
predicted to matter.

## 1. Research question

A human baby does not begin with a map, language, or a single score to
maximise. It begins with a body: hunger, thirst, cold, tiredness, pain —
competing drives whose urgency changes with physiological state — and it
learns by acting on the world and sensing the consequences. This project
asks a measurable version of that question:

> In a 3D survival environment, how much do (a) multi-drive homeostatic
> reward, (b) curiosity-driven exploration, and (c) memory that persists
> across deaths each contribute to learning to survive?

These are the first three components of a longer developmental programme
(body → agency → memory/map → caregiver/social learning → symbols →
self-model). This report covers the body/agency/memory stage and makes no
claim about consciousness; it measures survival behaviour only.

## 2. Related work

- **Homeostatic reinforcement learning:** reward as reduction of weighted
  physiological discomfort, so the value of food/water depends on body
  state (Keramati & Gutkin, 2014, *eLife*).
- **Reward prediction error:** dopaminergic learning signals encode
  better/worse-than-expected outcomes; PPO's advantage estimate is a
  modern descendant of temporal-difference learning (Schulman et al.,
  2017).
- **Curiosity / intrinsic motivation:** novelty bonuses drive exploration
  when extrinsic reward is sparse; pure novelty can be trapped by
  unlearnable noise, so learning-progress variants are a planned upgrade.
- **Cognitive maps and replay:** Tolman's rats, place/grid cells, and
  hippocampal replay motivate persistent spatial/danger memory.
- **Embodied 3D benchmarks:** Habitat, AI2-THOR and Isaac Sim provide
  photorealistic 3D RL environments; BlenderProc shows Blender's Python
  API can procedurally generate research scenes and synthetic data. Our
  environment trades photorealism for full transparency and ablatability,
  and uses Blender as the 3D authoring/visualisation layer.
- **Survival benchmarks:** Crafter's competing food/water/rest/health
  needs inspired the drive set.

## 3. Environment

- **World:** procedural fractal heightfield (101 × 101 grid over
  200 m × 200 m), carved river valley, water level at the 18th height
  percentile, moisture-based biomes. Entities per world: 240 trees,
  70 berry bushes (regrowing), 36 mushrooms (65% nutritious, 35% poison),
  60 rocks, 6 cave shelters, 14 rabbits (flee; catchable), 3 predators
  (hunt within 26 m by day, 34 m by night; attack = −14 health).
- **Body:** health/energy/hydration/rest/warmth, each 0–100. One step =
  2 m movement + 15 min physiology. Drives decay continuously (faster when
  active/hot); cold and wind drain warmth, shelter reduces heat loss;
  health falls when any drive is empty and regenerates only when fed,
  hydrated and warm. Death causes are classified (dehydration, starvation,
  exhaustion, cold, predator, injury).
- **Weather:** real Open-Meteo hourly data for Dhaka (snapshot fetched
  2026-12-19: 13.2 °C at fetch) drives temperature, rain, wind and
  day/night. The same pipeline supports Dalian winter (−2.9 °C at fetch),
  where cold dominates mortality.
- **Observation (44-dim, egocentric):** 5 drives, heading (sin/cos),
  local slope, temperature/day/rain, 16-ray semantic lidar (normalised
  distance + object type per ray, 30 m range), normalised age.
  No coordinates, no map.
- **Actions (8):** forward, backward, turn ±30°, strafe left/right,
  interact (drink/eat/catch, context-dependent), sleep (effective only
  when sheltered).
- **Reward:** `3.0 × weighted-discomfort reduction + 0.08 × Δhealth
  + curiosity − 0.01`, death penalty −20. Drive weights: health 3.0,
  hydration 2.2, warmth 2.0, energy 1.6, rest 1.2. Curiosity =
  `0.05 / √(visits to 4 m cell + 1)` when enabled.
- **Blender layer:** the identical world specification (JSON) builds the
  scene in Blender 4.5 LTS — biome-coloured terrain mesh, water, forest,
  shelters, creatures, agent and trajectory — exporting `.blend`, `.glb`
  and renders. Learning and visualisation therefore describe the same
  world, not two similar ones.

## 4. Method

- **Algorithm:** PPO implemented in pure NumPy (shared-trunk MLP
  44→128→128 tanh, policy + value heads, GAE λ=0.95, γ=0.995, clip 0.2,
  Adam lr 7×10⁻⁴ decaying, entropy 0.02 decaying, 8 parallel envs,
  rollout 256, 4 epochs, minibatch 512). Implemented from scratch so the
  student can inspect every gradient.
- **Conditions (one factor changed at a time):**
  1. *Full* — weighted drives + curiosity + lineage memory.
  2. *No curiosity* — curiosity bonus removed.
  3. *No lineage* — visit/danger memory reset at every death.
  4. *Single-drive* — reward from energy/health only.
  5. *Random* — untrained baseline.
- **Protocol:** 5 training seeds per condition, identical seed set across
  conditions (paired design), 122,880 environment steps per run
  (2.46 M steps total). Training worlds differ per run; evaluation uses
  20 held-out world seeds (500–519) never seen in training, stochastic
  policy, max 3,000 steps (31.25 simulated days) per life.
- **Metrics:** life length (simulated days), episodic return, survival
  rate, death-cause distribution, intake counts (berries/drinks/sleeps/
  attacks), exploration coverage (4 m cells visited).
- **Reproducibility:** `results/config.json` records the full protocol;
  `results/*.csv` contain every training episode, training-history point
  and evaluation episode; trained weights are saved per run.

## 5. Results

| Condition | Life length, held-out (days, mean ± SD across 5 seeds) | Survival rate | Berries | Drinks | Sleeps | Predator attacks | Cells explored |
|---|---|---|---|---|---|---|---|
| Random policy | 12.09 (20 episodes) | 5% | 4.7 | 10.1 | 66 | 2.2 | 52 |
| Single-drive reward | 18.96 ± 1.80 | 25% | 8.2 | 14.7 | 156 | 3.6 | 184 |
| No curiosity | 19.30 ± 1.78 | 22% | 7.9 | 16.1 | 121 | 3.5 | 162 |
| No lineage memory | 18.79 ± 1.82 | 25% | 9.8 | 13.7 | 139 | 3.1 | 186 |
| Full (weighted drives + curiosity + lineage) | 18.31 ± 2.36 | 22% | 7.6 | 15.6 | 147 | 3.5 | 161 |

Each PPO condition: 5 seeds × 20 held-out worlds = 100 evaluation lives.
Training life length rose from ~7 days to ~16 days over 122,880 steps in
all conditions (Figure 1). Deaths were dominated by dehydration
(30-38%), starvation (21-26%) and exhaustion (13-21%); predator deaths
were rare (0-4%) despite ~3.5 attacks survived per life (Figure 3).

**What the data shows.** (1) The agent genuinely learns survival:
+51-60% life length and 4-5x survival rate over random on worlds it never
trained on, with exploration coverage tripling (52 -> 161-186 cells).
Learning generalises across procedurally generated worlds, not just
memorised maps. (2) The component ablations are a null result at this
scale: full vs no-curiosity -1.00 d (paired t, p = 0.41), full vs
no-lineage -0.49 d (p = 0.75), full vs single-drive -0.65 d (p = 0.68).
Return values are not comparable across conditions because the reward
definition itself changes (e.g. removing curiosity removes that bonus);
life length is the common metric. (3) Plausible reasons: Dhaka's mild
weather makes warmth/rest drives rarely binding, resources are abundant
enough that a single food drive plus health penalty implicitly teaches
drinking/sleeping, 122,880 steps may be below the scale where curiosity
pays off, and lineage memory only helps within a world while evaluation
uses new worlds. Each reason is a testable prediction: Dalian winter
should make weighted drives matter, scarcer berries should make curiosity
matter, and same-world multi-life evaluation should make lineage matter.
That is the next experiment series, and this dataset is its baseline.

Figures: `figures/fig1_learning_curves.png` (survival and return during
training, mean ± SD across seeds), `fig2_ablation_survival.png`
(held-out survival by condition), `fig3_death_causes.png`,
`fig4_trajectory_map.png` (one evaluated life over terrain).

## 6. Limitations

- **Partial observability without recurrence:** the policy is feedforward;
  deterministic (argmax) evaluation collapses into action loops, so we
  report stochastic-policy evaluation. A recurrent (LSTM) policy or
  explicit episodic memory is the next architectural step — developmentally,
  memory is not optional.
- **Lineage memory is inherited memory, not individual survival.** Whether
  identity could continue through memory inheritance is a philosophical
  question this instrument can make concrete, not one it answers.
- **Physiology is game-scaled**, grounded in direction and relative rates
  (e.g. water loss rising with heat/activity) but not a medical model.
- **Lidar semantics are given, not learned.** A vision-based agent
  (RGB/depth from Blender renders, BlenderProc-style) is a planned stage.
- **One climate in the main study** (Dhaka). Dalian winter is supported
  and qualitatively far harsher; a climate-transfer study is future work.
- **No caregiver/social agent yet** — a real infant alone in a wilderness
  would not survive; the caregiver stage is where social learning enters.

## 7. Next stages

1. Recurrent policy + episodic memory; compare against feedforward.
2. Tools: collect wood, fire-making (warmth), shelter building.
3. Caregiver agent that feeds/protects/demonstrates, then withdraws.
4. Vision observations from Blender renders; learning-progress curiosity.
5. Climate transfer (Dhaka → Dalian) and same-world vs new-world lineage.
6. Developmental milestones battery: agency (self-caused vs external
   change), object permanence, detour/shortcut, drive trade-offs.

## 8. What this data can be used for

- A student research report/poster with a real ablation table and figures.
- Evidence of research skills for lab applications: environment design,
  RL implementation, experimental protocol, data analysis, honest limits.
- A baseline dataset for later stages (recurrence, caregiver, vision),
  where each new component must beat these numbers on held-out worlds.
