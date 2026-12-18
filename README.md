# Developmental Wilderness 3D

**Can an AI learn to survive from bodily needs alone — with no map, no
instructions, and no idea that it is code?**

I'm Apon Biswas, a bioengineering student at Dalian University of
Technology interested in developmental neuroscience: how does a developing
brain gradually become a self, starting from a body with competing drives?

This project explores that question with embodied reinforcement learning.

![3D wilderness world rendered in Blender](blender/render_overview.png)

## The world

- 200 m × 200 m procedural terrain: river valley, lakes, forest, grassland,
  dry land and rock highland, built and rendered in **Blender**
- 240 trees, 70 berry bushes, 36 mushrooms (some poisonous), 60 rocks,
  6 cave shelters, 14 rabbits, 3 predators
- Real weather data (Open-Meteo, Dhaka) drives temperature, rain and
  day/night

## The agent

- Egocentric senses only: five weighted body drives (health, energy,
  hydration, rest, warmth), heading, slope, weather, and a 16-ray semantic
  lidar. **It is never given the map or its coordinates.**
- Reward is weighted homeostatic drive reduction, plus a small curiosity
  bonus. Death carries a large penalty, and in the full system a danger
  memory is inherited by the next life.
- **PPO reinforcement learning implemented from scratch in NumPy** —
  actor-critic, GAE, clipped objective — so every part is inspectable.

## The experiment

4 conditions × 5 seeds, 122,880 training steps per run
(**2.46 million steps total**), evaluated on 20 held-out worlds the agents
never trained on:

| Condition | Life length (days) | Survival |
|---|---:|---:|
| Random | 12.1 | 5% |
| Full system | 18.3 ± 2.4 | 22% |
| No curiosity | 19.3 ± 1.8 | 22% |
| No memory across deaths | 18.8 ± 1.8 | 25% |
| Single-drive reward | 19.0 ± 1.8 | 25% |

![Ablation study](figures/fig2_ablation_survival.png)

## Findings

1. **A body with needs is enough to begin learning survival.** Trained
   agents lived ~50–60% longer than random in completely new worlds,
   finding territory near water and forest, drinking, eating, sleeping in
   shelter and surviving predator attacks — none of it programmed.
2. **Curiosity, memory across deaths, and the full multi-drive reward did
   not measurably beat simpler versions yet** (all paired tests p > 0.4 at
   5 seeds). The environment may be too forgiving, training too short, or
   the agent's memory too weak for those mechanisms to pay off.

My conclusion so far: development needs more than rewards — real memory,
a harder world, longer life, and probably a caregiver.

This is a student simulation study, not a claim about consciousness.
Full report: [RESEARCH.md](RESEARCH.md). Dataset: `results/`.
Simulation video: `simulation.mp4`.

## Run it

```bash
pip install -r requirements.txt
python experiments.py     # full ablation study (multi-seed)
python make_figures.py    # regenerate figures from results/
python make_video.py      # render simulation.mp4 from a trajectory
```

Blender scene builder: `blender/build_scene.py` (run inside Blender 4.5).

## Next steps

- Recurrent memory (the current policy is feedforward and partially blind)
- Harsher climate (Dalian winter) so warmth/shelter drives actually bind
- Scarcer resources so curiosity has something to earn
- A caregiver agent for social learning
