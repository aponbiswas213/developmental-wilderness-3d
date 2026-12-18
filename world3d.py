"""Developmental Wilderness 3D — research environment.

A continuous 3D wilderness (200 m x 200 m heightfield terrain) with an
embodied agent that receives ONLY egocentric observations: proprioception
(weighted body drives), a 16-ray semantic lidar, local slope, and weather
senses. It is never given the map, coordinates, or the fact that it is code.

The same world specification (JSON) drives:
  * this Gymnasium reinforcement-learning environment, and
  * the Blender scene builder (blender/build_scene.py), which renders the
    identical terrain/entities in 3D and exports .blend / glTF.

Time abstraction: one step = 2 m of movement and 15 minutes of physiology.
Weather is real Open-Meteo hourly data (Dhaka / Dalian snapshots saved by
the v1 project), cycled over the episode.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # environment still usable without gymnasium installed
    gym = None
    spaces = None

WORLD_SIZE = 200.0          # metres, square
GRID = 101                  # heightfield resolution (2 m cells)
STEP_MOVE = 2.0             # metres per action
PHYS_MINUTES = 15           # physiology minutes per step
LIDAR_RAYS = 16
LIDAR_RANGE = 30.0
SEMANTIC = {"none": 0, "tree": 1, "berry": 2, "mushroom": 3,
            "rock": 4, "shelter": 5, "water": 6, "predator": 7, "rabbit": 8}
DRIVE_WEIGHTS = {"health": 3.0, "warmth": 2.0, "hydration": 2.2,
                 "energy": 1.6, "rest": 1.2}
ACTIONS = ["forward", "backward", "turn_left", "turn_right",
           "strafe_left", "strafe_right", "interact", "sleep"]


def _fbm(rng: np.random.Generator, grid: int, octaves: int = 5) -> np.ndarray:
    """Fractal value noise, normalised to [0, 1]."""
    total = np.zeros((grid, grid))
    amp, freq = 1.0, 3
    for _ in range(octaves):
        coarse = rng.random((freq + 1, freq + 1))
        xs = np.linspace(0, freq, grid)
        x0 = np.floor(xs).astype(int).clip(0, freq - 1)
        fx = xs - x0
        sx = fx * fx * (3 - 2 * fx)
        tmp = (coarse[:, x0] * (1 - sx) + coarse[:, x0 + 1] * sx)
        ys = np.linspace(0, freq, grid)
        y0 = np.floor(ys).astype(int).clip(0, freq - 1)
        fy = ys - y0
        sy = fy * fy * (3 - 2 * fy)
        layer = tmp[y0, :] * (1 - sy)[:, None] + tmp[y0 + 1, :] * sy[:, None]
        total += amp * layer
        amp *= 0.5
        freq *= 2
    total -= total.min()
    return total / (total.max() + 1e-9)


@dataclass
class Entity:
    kind: str
    x: float
    y: float
    z: float
    amount: float = 1.0        # berries remaining, etc.
    heading: float = 0.0
    cooldown: int = 0

    def to_dict(self):
        return {"kind": self.kind, "x": round(self.x, 2), "y": round(self.y, 2),
                "z": round(self.z, 2), "amount": round(self.amount, 3)}


class World:
    """Procedural 3D wilderness: terrain, water, biomes, entities."""

    def __init__(self, seed: int = 11):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.rng = rng
        elev = _fbm(rng, GRID)
        moist = _fbm(rng, GRID)
        # carve a meandering river valley through the terrain
        xs = np.linspace(0, 1, GRID)
        river_y = 0.5 + 0.18 * np.sin(xs * 6.0 + rng.uniform(0, 6.28))
        yy = np.linspace(0, 1, GRID)[:, None]
        dist_river = np.abs(yy - river_y[None, :])
        elev = elev - 0.55 * np.exp(-(dist_river ** 2) / 0.004)
        self.height = elev * 16.0                      # metres
        self.moisture = moist
        self.water_level = float(np.percentile(self.height, 18))
        self.entities: list[Entity] = []
        self._populate(rng)
        self.spawn = self._find_spawn(rng)

    # --- terrain queries -------------------------------------------------
    def height_at(self, x: float, y: float) -> float:
        gx = np.clip(x / WORLD_SIZE * (GRID - 1), 0, GRID - 1.001)
        gy = np.clip(y / WORLD_SIZE * (GRID - 1), 0, GRID - 1.001)
        x0, y0 = int(gx), int(gy)
        fx, fy = gx - x0, gy - y0
        h = self.height
        return float(h[y0, x0] * (1 - fx) * (1 - fy) + h[y0, x0 + 1] * fx * (1 - fy)
                     + h[y0 + 1, x0] * (1 - fx) * fy + h[y0 + 1, x0 + 1] * fx * fy)

    def moisture_at(self, x, y):
        gx = int(np.clip(x / WORLD_SIZE * (GRID - 1), 0, GRID - 1))
        gy = int(np.clip(y / WORLD_SIZE * (GRID - 1), 0, GRID - 1))
        return float(self.moisture[gy, gx])

    def slope_at(self, x, y):
        d = 2.0
        dx = (self.height_at(x + d, y) - self.height_at(x - d, y)) / (2 * d)
        dy = (self.height_at(x, y + d) - self.height_at(x, y - d)) / (2 * d)
        return math.hypot(dx, dy), dx, dy

    def biome_at(self, x, y):
        z = self.height_at(x, y)
        if z < self.water_level:
            return "water"
        m = self.moisture_at(x, y)
        if z > self.water_level + 9:
            return "rock"
        if m > 0.62:
            return "forest"
        if m < 0.36:
            return "dry"
        return "grass"

    def _sample(self, rng, biomes, n, min_spacing=3.0):
        pts, tries = [], 0
        while len(pts) < n and tries < n * 60:
            tries += 1
            x, y = rng.uniform(4, WORLD_SIZE - 4, 2)
            if self.biome_at(x, y) not in biomes:
                continue
            if all((x - px) ** 2 + (y - py) ** 2 > min_spacing ** 2 for px, py in pts):
                pts.append((float(x), float(y)))
        return pts

    def _populate(self, rng):
        def add(kind, pts, amount=1.0):
            for x, y in pts:
                self.entities.append(Entity(kind, x, y, self.height_at(x, y),
                                            amount=amount,
                                            heading=float(rng.uniform(0, 6.28))))
        add("tree", self._sample(rng, ["forest", "grass"], 240, 3.5))
        add("berry", self._sample(rng, ["forest", "grass"], 70, 6.0))
        add("mushroom", self._sample(rng, ["forest"], 36, 6.0))
        add("rock", self._sample(rng, ["rock", "dry", "grass"], 60, 5.0))
        add("shelter", self._sample(rng, ["rock", "forest"], 6, 25.0))
        add("rabbit", self._sample(rng, ["grass", "dry"], 14, 10.0))
        add("predator", self._sample(rng, ["forest", "grass"], 3, 40.0))

    def _find_spawn(self, rng):
        pts = self._sample(rng, ["grass"], 40, 5.0)
        cx = WORLD_SIZE / 2
        pts.sort(key=lambda p: abs(p[0] - cx) + abs(p[1] - cx))
        return pts[0] if pts else (cx, cx)

    def spec(self) -> dict:
        """JSON world specification shared with Blender."""
        return {
            "seed": self.seed, "world_size": WORLD_SIZE, "grid": GRID,
            "water_level": round(self.water_level, 3),
            "height": np.round(self.height, 3).tolist(),
            "moisture": np.round(self.moisture, 3).tolist(),
            "spawn": [round(self.spawn[0], 2), round(self.spawn[1], 2)],
            "entities": [e.to_dict() for e in self.entities],
        }


def load_weather(climate: str) -> list[dict]:
    """Real Open-Meteo hourly snapshot saved by the v1 project."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "files", "agent_memory",
                        f"real_world_weather_{climate}.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        h = data["hourly"]
        return [{"time": h["time"][i], "temp": h["temperature_2m"][i],
                 "rain": h["precipitation"][i], "wind": h["wind_speed_10m"][i],
                 "is_day": bool(h["is_day"][i])} for i in range(len(h["time"]))]
    base = 13.2 if climate == "dhaka" else -2.9
    return [{"time": f"h{i}", "temp": base + 3 * math.sin(i / 24 * 6.28),
             "rain": 0.0, "wind": 8.0, "is_day": 6 < i % 24 < 18}
            for i in range(168)]


@dataclass
class Body:
    health: float = 100.0
    energy: float = 70.0
    hydration: float = 70.0
    rest: float = 80.0
    warmth: float = 70.0

    def discomfort(self, single_drive: bool = False) -> float:
        total = 0.0
        for k, w in DRIVE_WEIGHTS.items():
            if single_drive and k not in ("health", "energy"):
                continue
            th = 80.0 if k == "health" else 65.0
            d = max(0.0, th - getattr(self, k)) / th
            total += w * d * d
        return total

    def clip(self):
        for k in DRIVE_WEIGHTS:
            setattr(self, k, float(np.clip(getattr(self, k), 0, 100)))

    def as_dict(self):
        return {k: round(getattr(self, k), 2) for k in DRIVE_WEIGHTS}


class Wilderness3DEnv(gym.Env if gym else object):
    """Gymnasium environment: egocentric RL in the 3D wilderness.

    Config flags implement the ablation conditions:
      curiosity      count-based exploration bonus on/off
      lineage        visit/danger memory persists across deaths on/off
      single_drive   reward from energy only vs full weighted drives
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, seed=11, climate="dhaka", max_steps=3000,
                 curiosity=True, lineage=True, single_drive=False):
        self.world_seed = seed
        self.climate = climate
        self.max_steps = max_steps
        self.use_curiosity = curiosity
        self.use_lineage = lineage
        self.single_drive = single_drive
        self.weather = load_weather(climate)
        self.obs_dim = 5 + 2 + 1 + 3 + LIDAR_RAYS * 2 + 1
        if gym:
            self.action_space = spaces.Discrete(len(ACTIONS))
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.visit_counts: dict = {}
        self.danger_cells: dict = {}
        self.generation = 0
        self.rng = np.random.default_rng(seed * 7919 + 13)

    # --- helpers ---------------------------------------------------------
    def _cell(self, x, y):
        return (int(x // 4), int(y // 4))

    def _nearby(self, kind, radius):
        return [e for e in self.world.entities if e.kind == kind
                and (e.x - self.x) ** 2 + (e.y - self.y) ** 2 <= radius ** 2]

    def _lidar(self):
        """16 semantic rays: normalised distance + object type per ray."""
        ents = self.world.entities
        ex = np.array([e.x for e in ents]); ey = np.array([e.y for e in ents])
        kind = np.array([SEMANTIC[e.kind] for e in ents])
        radius = np.where(np.isin(kind, [SEMANTIC["shelter"], SEMANTIC["rock"]]), 1.6, 1.0)
        angs = self.heading + np.arange(LIDAR_RAYS) * 2 * math.pi / LIDAR_RAYS
        dx, dy = np.cos(angs), np.sin(angs)                      # (rays,)
        vx, vy = ex - self.x, ey - self.y                        # (ents,)
        proj = np.outer(dx, vx) + np.outer(dy, vy)               # (rays, ents)
        perp = np.abs(np.outer(dx, vy) - np.outer(dy, vx))
        hit = (proj > 0) & (proj <= LIDAR_RANGE) & (perp < radius[None, :])
        proj_masked = np.where(hit, proj, LIDAR_RANGE + 1)
        best_idx = np.argmin(proj_masked, axis=1)
        best_d = proj_masked[np.arange(LIDAR_RAYS), best_idx]
        best_t = np.where(best_d <= LIDAR_RANGE, kind[best_idx], 0)
        best_d = np.minimum(best_d, LIDAR_RANGE)
        # water / boundary along each ray (sampled)
        ds = np.arange(2, LIDAR_RANGE, 2.0)
        px = self.x + np.outer(dx, ds); py = self.y + np.outer(dy, ds)
        gx = np.clip((px / WORLD_SIZE * (GRID - 1)).astype(int), 0, GRID - 1)
        gy = np.clip((py / WORLD_SIZE * (GRID - 1)).astype(int), 0, GRID - 1)
        heights = self.world.height[gy, gx]
        outside = (px < 0) | (px >= WORLD_SIZE) | (py < 0) | (py >= WORLD_SIZE)
        water = (heights < self.world.water_level) & ~outside
        for mask, sem in ((water, SEMANTIC["water"]), (outside, SEMANTIC["rock"])):
            first = np.where(mask.any(axis=1), np.argmax(mask, axis=1), len(ds))
            d_first = np.where(first < len(ds), ds[np.minimum(first, len(ds) - 1)], LIDAR_RANGE + 1)
            closer = d_first < best_d
            best_d = np.where(closer, d_first, best_d)
            best_t = np.where(closer, sem, best_t)
        out = np.zeros(LIDAR_RAYS * 2, dtype=np.float32)
        out[0::2] = best_d / LIDAR_RANGE
        out[1::2] = best_t / 8.0
        return out

    def _obs(self):
        b = self.body
        wx = self.weather[(self.t // 4) % len(self.weather)]
        slope, _, _ = self.world.slope_at(self.x, self.y)
        obs = np.concatenate([
            np.array([b.health, b.energy, b.hydration, b.rest, b.warmth],
                     dtype=np.float32) / 100.0,
            np.array([math.sin(self.heading), math.cos(self.heading),
                      min(slope, 1.5) / 1.5,
                      np.clip(wx["temp"] / 35.0, -1, 1),
                      1.0 if wx["is_day"] else 0.0,
                      min(wx["rain"], 5.0) / 5.0], dtype=np.float32),
            self._lidar(),
            np.array([min(1.0, self.age / self.max_steps)], dtype=np.float32),
        ]).astype(np.float32)
        return obs

    # --- Gymnasium API ---------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.world = World(self.world_seed)
        self.x, self.y = self.world.spawn
        self.heading = float(self.rng.uniform(0, 6.28))
        self.body = Body()
        self.t = 0
        self.age = 0
        self.generation += 1
        if not self.use_lineage:
            self.visit_counts, self.danger_cells = {}, {}
        self.events = []
        self.intake = {"berries": 0, "drinks": 0, "rabbits": 0,
                       "mushrooms_good": 0, "mushrooms_poison": 0,
                       "sleeps": 0, "attacks": 0}
        return self._obs(), {"generation": self.generation}

    def step(self, action: int):
        action = int(action)
        self.t += 1
        self.age += 1
        wx = self.weather[(self.t // 4) % len(self.weather)]
        before = self.body.discomfort(self.single_drive)
        health_before = self.body.health
        event = None
        active = action < 6

        # --- movement in continuous 3D terrain ---
        if action in (0, 1, 4, 5):
            ang = self.heading + {0: 0, 1: math.pi, 4: math.pi / 2,
                                  5: -math.pi / 2}[action]
            slope, gx, gy = self.world.slope_at(self.x, self.y)
            uphill = gx * math.cos(ang) + gy * math.sin(ang)
            speed = STEP_MOVE * float(np.clip(1.0 - 0.55 * uphill, 0.35, 1.3))
            nx = np.clip(self.x + speed * math.cos(ang), 1, WORLD_SIZE - 1)
            ny = np.clip(self.y + speed * math.sin(ang), 1, WORLD_SIZE - 1)
            blocked = self.world.height_at(nx, ny) < self.world.water_level
            for e in self.world.entities:
                if e.kind in ("tree", "rock", "shelter") and \
                        (e.x - nx) ** 2 + (e.y - ny) ** 2 < 1.2 ** 2:
                    blocked = True
                    break
            if not blocked:
                self.x, self.y = float(nx), float(ny)
            else:
                event = "blocked"
        elif action == 2:
            self.heading += math.pi / 6
        elif action == 3:
            self.heading -= math.pi / 6

        tile = self.world.biome_at(self.x, self.y)
        sheltered = bool(self._nearby("shelter", 4.0)) or tile == "forest"

        # --- interaction ---
        if action == 6:
            berries = [e for e in self._nearby("berry", 3.5) if e.amount > 0.2]
            mushrooms = self._nearby("mushroom", 3.5)
            rabbits = self._nearby("rabbit", 3.5)
            near_water = any(
                self.world.height_at(self.x + 3 * math.cos(a),
                                     self.y + 3 * math.sin(a))
                < self.world.water_level
                for a in np.linspace(0, 6.28, 8, endpoint=False))
            if near_water and self.body.hydration < 92:
                self.body.hydration += 45
                self.intake["drinks"] += 1
                event = "drank"
            elif berries:
                e = berries[0]
                self.body.energy += 45 * e.amount
                e.amount = 0.0
                self.intake["berries"] += 1
                event = "ate_berries"
            elif rabbits and self.rng.random() < 0.6:
                self.body.energy += 45
                rabbits[0].x, rabbits[0].y = self.rng.uniform(10, 190, 2)
                self.intake["rabbits"] += 1
                event = "caught_rabbit"
            elif mushrooms:
                e = mushrooms[0]
                self.world.entities.remove(e)
                if self.rng.random() < 0.65:
                    self.body.energy += 25
                    self.intake["mushrooms_good"] += 1
                    event = "mushroom_good"
                else:
                    self.body.health -= 18
                    self.intake["mushrooms_poison"] += 1
                    event = "mushroom_poison"
        if action == 7 and sheltered:
            self.body.rest += 8
            self.intake["sleeps"] += 1
            event = "slept"

        # --- physiology (15 min per step) ---
        b = self.body
        b.energy -= 0.18 if active else 0.06
        b.hydration -= 0.15 + max(0.0, wx["temp"] - 25) * 0.008
        b.rest -= 0.15 if active else 0.03
        cold = max(0.0, 12 - wx["temp"]) * 0.035 + wx["wind"] * 0.004
        if sheltered:
            cold *= 0.35
        b.warmth -= cold
        if wx["temp"] > 18 and wx["is_day"]:
            b.warmth += 0.25
        if self._nearby("shelter", 4.0):
            b.warmth += 0.55
        elif tile == "forest":
            b.warmth += 0.30
        if wx["rain"] > 0:
            b.hydration += 0.4
            b.warmth -= 0.15

        # --- creatures ---
        for e in self.world.entities:
            if e.kind == "rabbit":
                d = math.hypot(e.x - self.x, e.y - self.y)
                if d < 8:
                    ang = math.atan2(e.y - self.y, e.x - self.x)
                    e.x = float(np.clip(e.x + 2.4 * math.cos(ang), 2, 198))
                    e.y = float(np.clip(e.y + 2.4 * math.sin(ang), 2, 198))
                elif self.rng.random() < 0.3:
                    e.heading += self.rng.uniform(-0.8, 0.8)
                    nx = e.x + 1.5 * math.cos(e.heading)
                    ny = e.y + 1.5 * math.sin(e.heading)
                    if self.world.height_at(nx, ny) > self.world.water_level:
                        e.x, e.y = float(nx), float(ny)
            elif e.kind == "predator":
                e.cooldown = max(0, e.cooldown - 1)
                d = math.hypot(e.x - self.x, e.y - self.y)
                detect = 26 if wx["is_day"] else 34
                if d < detect and e.cooldown == 0 and self.rng.random() < 0.6:
                    ang = math.atan2(self.y - e.y, self.x - e.x)
                    e.x += 2.2 * math.cos(ang)
                    e.y += 2.2 * math.sin(ang)
                elif self.rng.random() < 0.3:
                    e.heading += self.rng.uniform(-0.6, 0.6)
                    e.x = float(np.clip(e.x + 1.6 * math.cos(e.heading), 2, 198))
                    e.y = float(np.clip(e.y + 1.6 * math.sin(e.heading), 2, 198))
                if math.hypot(e.x - self.x, e.y - self.y) < 2.2 and e.cooldown == 0:
                    b.health -= 14
                    e.cooldown = 24
                    self.intake["attacks"] += 1
                    event = "predator_attack"
                    cell = self._cell(self.x, self.y)
                    self.danger_cells[cell] = self.danger_cells.get(cell, 0) + 1
                    e.x, e.y = self.rng.uniform(10, 190, 2)

        for k in ("energy", "hydration", "rest", "warmth"):
            if getattr(b, k) <= 0:
                b.health -= 0.80
        if b.energy > 35 and b.hydration > 35 and b.warmth > 35:
            b.health += 0.10
        b.clip()
        for e in self.world.entities:
            if e.kind == "berry":
                e.amount = min(1.0, e.amount + 0.002)

        # --- reward: weighted homeostatic drive reduction ---
        cell = self._cell(self.x, self.y)
        visits = self.visit_counts.get(cell, 0)
        curiosity = 0.05 / math.sqrt(visits + 1) if self.use_curiosity else 0.0
        self.visit_counts[cell] = visits + 1
        reward = (3.0 * (before - b.discomfort(self.single_drive))
                  + 0.08 * (b.health - health_before) + curiosity - 0.01)

        dead = b.health <= 0
        cause = None
        if dead:
            cause = ("predator" if event == "predator_attack" else
                     "dehydration" if b.hydration <= 0 else
                     "cold" if b.warmth <= 0 else
                     "starvation" if b.energy <= 0 else
                     "exhaustion" if b.rest <= 0 else "injury")
            reward -= 20.0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    c = (cell[0] + dx, cell[1] + dy)
                    self.danger_cells[c] = self.danger_cells.get(c, 0) + 0.6
        truncated = self.age >= self.max_steps
        if event:
            self.events.append({"age": self.age, "event": event,
                                "x": round(self.x, 1), "y": round(self.y, 1)})
        info = {
            "generation": self.generation, "age_steps": self.age,
            "age_days": round(self.age * PHYS_MINUTES / 1440, 3),
            "x": round(self.x, 2), "y": round(self.y, 2),
            "z": round(self.world.height_at(self.x, self.y), 2),
            "heading": round(self.heading, 3), "biome": tile,
            "action": ACTIONS[action], "event": event,
            "body": b.as_dict(), "weather": wx,
            "cells_visited": len(self.visit_counts),
            "intake": dict(self.intake),
            "death_cause": cause,
        }
        return self._obs(), float(reward), bool(dead), bool(truncated), info


if __name__ == "__main__":
    env = Wilderness3DEnv(seed=11, climate="dhaka")
    obs, _ = env.reset()
    print("obs_dim", env.obs_dim, "entities", len(env.world.entities),
          "spawn", env.world.spawn, "water_level", round(env.world.water_level, 2))
    rng = np.random.default_rng(0)
    total = 0.0
    for i in range(2000):
        obs, r, dead, trunc, info = env.step(int(rng.integers(8)))
        total += r
        if dead or trunc:
            print("episode ended", i, info["death_cause"], info["age_days"],
                  "days, intake", info["intake"])
            break
    print("random-policy total reward", round(total, 2))
