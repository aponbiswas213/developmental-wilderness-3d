"""Multi-seed ablation experiments for Developmental Wilderness 3D.

Conditions (one factor changed at a time vs. full):
  full          weighted drives + curiosity + lineage memory
  no_curiosity  curiosity bonus removed
  no_lineage    visit/danger memory reset at every death
  single_drive  reward from energy/health only (no thirst/rest/warmth drives)

Protocol: 5 training seeds per condition, identical seed set across
conditions (paired design), PPO 122,880 environment steps per run,
evaluation on 20 held-out world seeds (500-519) never used in training,
stochastic policy. Random-policy baseline on the same held-out worlds.

Outputs in results/:
  config.json, training_episodes.csv, training_history.csv,
  evaluation.csv, summary.csv
"""
from __future__ import annotations

import csv
import json
import os
from multiprocessing import Pool

import numpy as np

from ppo import evaluate, train_ppo
from world3d import Wilderness3DEnv

CONDITIONS = {
    "full": dict(curiosity=True, lineage=True, single_drive=False),
    "no_curiosity": dict(curiosity=False, lineage=True, single_drive=False),
    "no_lineage": dict(curiosity=True, lineage=False, single_drive=False),
    "single_drive": dict(curiosity=True, lineage=True, single_drive=True),
}
SEEDS = [0, 1, 2, 3, 4]
TRAIN_STEPS = 122880
EVAL_WORLD_SEEDS = list(range(500, 520))
CLIMATE = "dhaka"
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def run_one(job):
    condition, seed = job
    cfg = CONDITIONS[condition]

    def make_train(i):
        return Wilderness3DEnv(seed=100 + seed * 20 + i, climate=CLIMATE, **cfg)

    agent, history, finished = train_ppo(
        make_train, total_steps=TRAIN_STEPS, seed=seed,
        lr=7e-4, entropy_coef=0.02)
    agent_path = os.path.join(RESULTS, f"agent_{condition}_seed{seed}.npz")
    agent.save(agent_path)

    def make_eval(i):
        return Wilderness3DEnv(seed=EVAL_WORLD_SEEDS[i], climate=CLIMATE, **cfg)

    evals = evaluate(agent, make_eval, episodes=len(EVAL_WORLD_SEEDS),
                     seed=999, deterministic=False)
    return {
        "condition": condition, "seed": seed,
        "history": [{**h, "condition": condition, "seed": seed} for h in history],
        "episodes": [{**{k: v for k, v in f.items() if k != "intake"},
                      **{f"intake_{k}": v for k, v in f["intake"].items()},
                      "condition": condition, "seed": seed} for f in finished],
        "evals": [{**{k: v for k, v in e.items() if k not in ("intake", "path")},
                   **{f"intake_{k}": v for k, v in e["intake"].items()},
                   "condition": condition, "seed": seed} for e in evals],
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path, len(rows), "rows")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    config = {
        "conditions": CONDITIONS, "seeds": SEEDS,
        "train_steps_per_run": TRAIN_STEPS,
        "eval_world_seeds": EVAL_WORLD_SEEDS, "climate": CLIMATE,
        "algorithm": "PPO (NumPy implementation), gamma=0.995, lambda=0.95, "
                     "lr=7e-4 decaying, entropy=0.02 decaying, 8 envs, "
                     "rollout=256, epochs=4, minibatch=512, hidden=128x128",
        "observation": "44-dim egocentric: 5 drives, heading, slope, "
                       "weather (3), 16-ray semantic lidar (32), age",
        "actions": 8,
        "weather_source": "Open-Meteo real hourly data, Dhaka snapshot "
                          "fetched 2026-12-19",
    }
    with open(os.path.join(RESULTS, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    jobs = [(c, s) for c in CONDITIONS for s in SEEDS]
    with Pool(4) as pool:
        results = pool.map(run_one, jobs)

    # random baseline on held-out worlds
    def make_eval(i):
        return Wilderness3DEnv(seed=EVAL_WORLD_SEEDS[i], climate=CLIMATE)
    random_evals = evaluate(None, make_eval, episodes=len(EVAL_WORLD_SEEDS),
                            seed=999)
    random_rows = [{**{k: v for k, v in e.items() if k not in ("intake", "path")},
                    **{f"intake_{k}": v for k, v in e["intake"].items()},
                    "condition": "random", "seed": -1} for e in random_evals]

    write_csv(os.path.join(RESULTS, "training_history.csv"),
              [h for r in results for h in r["history"]])
    write_csv(os.path.join(RESULTS, "training_episodes.csv"),
              [e for r in results for e in r["episodes"]])
    eval_rows = [e for r in results for e in r["evals"]] + random_rows
    write_csv(os.path.join(RESULTS, "evaluation.csv"), eval_rows)

    # summary: mean +/- std across seeds (seed means first, paired design)
    summary = []
    for condition in list(CONDITIONS) + ["random"]:
        rows = [e for e in eval_rows if e["condition"] == condition]
        seed_means_age, seed_means_ret = [], []
        for s in sorted({r["seed"] for r in rows}):
            sr = [r for r in rows if r["seed"] == s]
            seed_means_age.append(np.mean([r["age_days"] for r in sr]))
            seed_means_ret.append(np.mean([r["return"] for r in sr]))
        causes = {}
        for r in rows:
            causes[r["death_cause"]] = causes.get(r["death_cause"], 0) + 1
        summary.append({
            "condition": condition,
            "n_seeds": len(seed_means_age),
            "eval_episodes": len(rows),
            "age_days_mean": round(float(np.mean(seed_means_age)), 3),
            "age_days_std_across_seeds": round(float(np.std(seed_means_age)), 3),
            "return_mean": round(float(np.mean(seed_means_ret)), 3),
            "return_std_across_seeds": round(float(np.std(seed_means_ret)), 3),
            "survival_rate": round(causes.get("survived", 0) / len(rows), 3),
            "death_causes": json.dumps(causes),
            "mean_berries": round(float(np.mean([r["intake_berries"] for r in rows])), 2),
            "mean_drinks": round(float(np.mean([r["intake_drinks"] for r in rows])), 2),
            "mean_sleeps": round(float(np.mean([r["intake_sleeps"] for r in rows])), 2),
            "mean_attacks": round(float(np.mean([r["intake_attacks"] for r in rows])), 2),
            "mean_cells_visited": round(float(np.mean([r["cells_visited"] for r in rows])), 1),
        })
    write_csv(os.path.join(RESULTS, "summary.csv"), summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
