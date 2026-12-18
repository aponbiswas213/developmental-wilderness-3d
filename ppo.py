"""PPO (Proximal Policy Optimization) in pure NumPy.

Implemented from scratch so every part of the learning algorithm is
inspectable by the student: MLP actor-critic, Generalized Advantage
Estimation, clipped surrogate objective, Adam optimiser. No black box.

Reference: Schulman et al. (2017), "Proximal Policy Optimization
Algorithms", arXiv:1707.06347.
"""
from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, params, lr=3e-4):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.lr = lr

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = np.clip(g, -5, 5)
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class ActorCritic:
    """Shared-trunk MLP: obs -> 128 -> 128 (tanh) -> policy logits + value."""

    def __init__(self, obs_dim, n_actions, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        def w(a, b, scale=1.0):
            return (rng.standard_normal((a, b)) * np.sqrt(2.0 / a) * scale).astype(np.float64)
        self.params = [
            w(obs_dim, hidden), np.zeros(hidden),
            w(hidden, hidden), np.zeros(hidden),
            w(hidden, n_actions, 0.01), np.zeros(n_actions),
            w(hidden, 1, 0.1), np.zeros(1),
        ]
        self.n_actions = n_actions

    def forward(self, obs):
        W1, b1, W2, b2, Wp, bp, Wv, bv = self.params
        h1 = np.tanh(obs @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        logits = h2 @ Wp + bp
        value = (h2 @ Wv + bv).ravel()
        cache = (obs, h1, h2)
        return logits, value, cache

    def act(self, obs, deterministic=False, rng=None):
        logits, value, _ = self.forward(obs[None, :])
        logits = logits[0] - logits[0].max()
        probs = np.exp(logits)
        probs /= probs.sum()
        if deterministic:
            action = int(np.argmax(probs))
        else:
            action = int(rng.choice(self.n_actions, p=probs))
        return action, float(np.log(probs[action] + 1e-9)), float(value[0]), probs

    def update(self, obs, actions, old_logp, advantages, returns,
               clip=0.2, entropy_coef=0.01, value_coef=0.5):
        """One PPO minibatch gradient step; returns loss components."""
        n = len(obs)
        logits, value, (x, h1, h2) = self.forward(obs)
        logits_s = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits_s)
        probs = exp / exp.sum(axis=1, keepdims=True)
        logp_all = np.log(probs + 1e-9)
        logp = logp_all[np.arange(n), actions]
        ratio = np.exp(logp - old_logp)
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        clipped = np.clip(ratio, 1 - clip, 1 + clip)
        use_clipped = (adv * clipped) < (adv * ratio)
        entropy = -(probs * logp_all).sum(axis=1).mean()
        value_loss = np.mean((value - returns) ** 2)

        # gradients
        dlogits = np.zeros_like(logits)
        coeff = np.where(use_clipped, 0.0, -ratio * adv / n)
        onehot = np.zeros_like(logits)
        onehot[np.arange(n), actions] = 1.0
        dlogits += coeff[:, None] * (onehot - probs)
        dlogits += -entropy_coef * (-(probs * (logp_all + entropy))) / n
        dvalue = value_coef * 2 * (value - returns) / n

        W1, b1, W2, b2, Wp, bp, Wv, bv = self.params
        gWp = h2.T @ dlogits
        gbp = dlogits.sum(axis=0)
        gWv = h2.T @ dvalue[:, None]
        gbv = np.array([dvalue.sum()])
        dh2 = dlogits @ Wp.T + dvalue[:, None] @ Wv.T
        dz2 = dh2 * (1 - h2 ** 2)
        gW2 = h1.T @ dz2
        gb2 = dz2.sum(axis=0)
        dh1 = dz2 @ W2.T
        dz1 = dh1 * (1 - h1 ** 2)
        gW1 = x.T @ dz1
        gb1 = dz1.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gWp, gbp, gWv, gbv]
        policy_loss = -np.mean(np.minimum(ratio * adv, clipped * adv))
        return grads, {"policy_loss": float(policy_loss),
                       "value_loss": float(value_loss),
                       "entropy": float(entropy)}

    def save(self, path):
        np.savez(path, *self.params)

    def load(self, path):
        data = np.load(path)
        self.params = [data[f"arr_{i}"] for i in range(len(self.params))]


def train_ppo(make_env, total_steps=60000, seed=0, n_envs=8,
              rollout=256, gamma=0.995, lam=0.95, lr=3e-4,
              entropy_coef=0.01, log_every=8192, on_episode=None):
    """Train PPO across parallel (sequential) env instances.

    make_env(i) -> env. Returns (agent, history list of dicts).
    """
    rng = np.random.default_rng(seed)
    envs = [make_env(i) for i in range(n_envs)]
    obs_dim = envs[0].obs_dim
    n_actions = 8
    agent = ActorCritic(obs_dim, n_actions, seed=seed)
    optimiser = Adam(agent.params, lr=lr)
    observations = []
    for i, env in enumerate(envs):
        o, _ = env.reset(seed=seed * 1000 + i)
        observations.append(o)
    observations = np.array(observations, dtype=np.float64)

    history = []
    ep_return = np.zeros(n_envs)
    ep_len = np.zeros(n_envs, dtype=int)
    finished = []          # (return, length, death_cause, intake, cells)
    steps_done = 0
    next_log = log_every

    while steps_done < total_steps:
        buf_o, buf_a, buf_logp, buf_r, buf_v, buf_done = [], [], [], [], [], []
        for _ in range(rollout):
            logits, values, _ = agent.forward(observations)
            logits_s = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits_s)
            probs /= probs.sum(axis=1, keepdims=True)
            actions = np.array([rng.choice(n_actions, p=probs[i])
                                for i in range(n_envs)])
            logp = np.log(probs[np.arange(n_envs), actions] + 1e-9)
            rewards = np.zeros(n_envs)
            dones = np.zeros(n_envs)
            next_obs = np.zeros_like(observations)
            for i, env in enumerate(envs):
                o, r, dead, trunc, info = env.step(int(actions[i]))
                rewards[i] = r
                ep_return[i] += r
                ep_len[i] += 1
                if dead or trunc:
                    dones[i] = 1.0
                    finished.append({
                        "return": float(ep_return[i]), "length": int(ep_len[i]),
                        "age_days": info["age_days"],
                        "death_cause": info["death_cause"] or "survived",
                        "intake": info["intake"],
                        "cells_visited": info["cells_visited"],
                        "generation": info["generation"],
                        "train_step": steps_done,
                    })
                    if on_episode:
                        on_episode(finished[-1])
                    ep_return[i] = 0
                    ep_len[i] = 0
                    o, _ = env.reset()
                next_obs[i] = o
            buf_o.append(observations.copy())
            buf_a.append(actions)
            buf_logp.append(logp)
            buf_r.append(rewards)
            buf_v.append(values)
            buf_done.append(dones)
            observations = next_obs
            steps_done += n_envs

        # GAE
        _, last_values, _ = agent.forward(observations)
        advantages = np.zeros((rollout, n_envs))
        gae = np.zeros(n_envs)
        for t in reversed(range(rollout)):
            next_v = last_values if t == rollout - 1 else buf_v[t + 1]
            delta = buf_r[t] + gamma * next_v * (1 - buf_done[t]) - buf_v[t]
            gae = delta + gamma * lam * (1 - buf_done[t]) * gae
            advantages[t] = gae
        returns = advantages + np.array(buf_v)

        flat_o = np.array(buf_o).reshape(-1, obs_dim)
        flat_a = np.array(buf_a).ravel()
        flat_logp = np.array(buf_logp).ravel()
        flat_adv = advantages.ravel()
        flat_ret = returns.ravel()
        frac = steps_done / total_steps
        optimiser.lr = lr * max(0.1, 1 - frac)
        ent = entropy_coef * max(0.2, 1 - frac)
        losses = {}
        for _ in range(4):
            idx = rng.permutation(len(flat_o))
            for start in range(0, len(idx), 512):
                mb = idx[start:start + 512]
                grads, losses = agent.update(
                    flat_o[mb], flat_a[mb], flat_logp[mb],
                    flat_adv[mb], flat_ret[mb], entropy_coef=ent)
                optimiser.step(agent.params, grads)

        if steps_done >= next_log:
            recent = finished[-30:]
            history.append({
                "train_step": steps_done,
                "episodes_finished": len(finished),
                "mean_return_recent": float(np.mean([f["return"] for f in recent])) if recent else None,
                "mean_age_days_recent": float(np.mean([f["age_days"] for f in recent])) if recent else None,
                **losses,
            })
            next_log += log_every
    return agent, history, finished


def evaluate(agent, make_env, episodes=10, seed=999, deterministic=True,
             record_path=False):
    """Held-out evaluation; optionally record agent trajectory."""
    rng = np.random.default_rng(seed)
    results = []
    for ep in range(episodes):
        env = make_env(ep)
        obs, _ = env.reset(seed=seed + ep)
        total, path = 0.0, []
        while True:
            if agent is None:      # random baseline
                action = int(rng.integers(8))
            else:
                action, _, _, _ = agent.act(obs.astype(np.float64),
                                            deterministic=deterministic, rng=rng)
            obs, r, dead, trunc, info = env.step(action)
            total += r
            if record_path:
                path.append({"x": info["x"], "y": info["y"], "z": info["z"],
                             "age_days": info["age_days"], "event": info["event"],
                             "body": info["body"]})
            if dead or trunc:
                results.append({
                    "return": total, "age_days": info["age_days"],
                    "death_cause": info["death_cause"] or "survived",
                    "intake": info["intake"],
                    "cells_visited": info["cells_visited"],
                    "path": path if record_path else None,
                    "world_seed": getattr(env, "world_seed", None),
                })
                break
    return results
