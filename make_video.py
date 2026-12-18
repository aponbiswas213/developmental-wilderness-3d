"""Render a watchable simulation video from a recorded trajectory.

Top-down terrain (same world spec as Blender) + agent + trail + body-drive
HUD + event labels, encoded to MP4 with ffmpeg.
"""
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
spec = json.load(open(os.path.join(HERE, "results/world_spec_seed500.json")))
traj = json.load(open(os.path.join(HERE, "results/trajectory_full_seed0.json")))

WORLD = 200.0
MAP = 760           # map pixels
PANEL = 300
H = MAP
height = np.array(spec["height"])
moisture = np.array(spec["moisture"])
water_level = spec["water_level"]


def terrain_image():
    grid = height.shape[0]
    img = np.zeros((grid, grid, 3), dtype=np.uint8)
    for r in range(grid):
        for c in range(grid):
            z, m = height[r, c], moisture[r, c]
            if z < water_level:
                col = (14, 116, 233)
            elif z < water_level + 0.4:
                col = (214, 196, 138)
            elif z > water_level + 9:
                col = (120, 124, 130)
            elif m > 0.62:
                col = (34, 110, 52)
            elif m < 0.36:
                col = (196, 174, 105)
            else:
                col = (96, 168, 80)
            shade = 0.82 + 0.36 * (z - height.min()) / (height.max() - height.min())
            img[grid - 1 - r, c] = np.clip(np.array(col) * shade, 0, 255)
    base = Image.fromarray(img).resize((MAP, MAP), Image.BILINEAR)
    d = ImageDraw.Draw(base)
    styles = {"tree": ((20, 83, 45), 3), "berry": ((236, 72, 153), 4),
              "mushroom": ((220, 38, 38), 3), "rock": ((100, 116, 139), 4),
              "shelter": ((15, 23, 42), 8), "rabbit": ((248, 250, 252), 3),
              "predator": ((239, 68, 68), 6)}
    for e in spec["entities"]:
        col, rad = styles[e["kind"]]
        x, y = e["x"] / WORLD * MAP, MAP - e["y"] / WORLD * MAP
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
    return base


BASE = terrain_image()
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    FONT_S = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
except Exception:
    FONT = FONT_S = ImageFont.load_default()

DRIVES = [("health", (239, 68, 68)), ("energy", (34, 197, 94)),
          ("hydration", (14, 165, 233)), ("rest", (168, 85, 247)),
          ("warmth", (245, 158, 11))]


def frame(idx):
    img = Image.new("RGB", (MAP + PANEL, H), (15, 23, 42))
    img.paste(BASE, (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    pts = traj[:idx + 1]
    coords = [(p["x"] / WORLD * MAP, MAP - p["y"] / WORLD * MAP) for p in pts[::3]]
    if len(coords) > 1:
        d.line(coords, fill=(249, 115, 22), width=3)
    p = traj[idx]
    x, y = p["x"] / WORLD * MAP, MAP - p["y"] / WORLD * MAP
    d.ellipse([x - 16, y - 16, x + 16, y + 16], outline=(255, 255, 255), width=2)
    d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(37, 99, 235),
              outline=(255, 255, 255), width=2)
    # HUD
    px = MAP + 18
    d.text((px, 18), "Developmental", font=FONT, fill=(255, 255, 255))
    d.text((px, 46), "Wilderness 3D", font=FONT, fill=(255, 255, 255))
    d.text((px, 84), f"Day {p['age_days']:.1f} / 31.3", font=FONT,
           fill=(125, 211, 252))
    d.text((px, 116), "Trained PPO agent", font=FONT_S, fill=(203, 213, 225))
    d.text((px, 140), "Held-out world 500", font=FONT_S, fill=(203, 213, 225))
    y0 = 190
    for name, col in DRIVES:
        val = p["body"][name]
        d.text((px, y0), name.capitalize(), font=FONT_S, fill=(226, 232, 240))
        d.rounded_rectangle([px, y0 + 24, px + PANEL - 36, y0 + 40], 8,
                            fill=(51, 65, 85))
        d.rounded_rectangle([px, y0 + 24, px + (PANEL - 36) * val / 100, y0 + 40],
                            8, fill=col)
        d.text((px + PANEL - 78, y0), f"{val:.0f}", font=FONT_S,
               fill=(226, 232, 240))
        y0 += 62
    # recent event
    event = None
    for q in reversed(traj[max(0, idx - 40):idx + 1]):
        if q.get("event"):
            event = q["event"].replace("_", " ")
            break
    if event:
        d.rounded_rectangle([px, y0 + 6, px + PANEL - 36, y0 + 52], 10,
                            fill=(30, 41, 59))
        d.text((px + 12, y0 + 17), event, font=FONT_S, fill=(253, 224, 71))
    d.text((px, H - 64), "Blue dot = agent", font=FONT_S, fill=(203, 213, 225))
    d.text((px, H - 40), "Orange = its path", font=FONT_S, fill=(203, 213, 225))
    return img


def main():
    out = os.path.join(HERE, "simulation.mp4")
    step = 5
    indices = list(range(0, len(traj), step))
    if indices[-1] != len(traj) - 1:
        indices.append(len(traj) - 1)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{MAP + PANEL}x{H}", "-r", "20", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in indices:
        proc.stdin.write(np.asarray(frame(i)).tobytes())
    # hold final frame 1.5 s
    last = np.asarray(frame(len(traj) - 1)).tobytes()
    for _ in range(30):
        proc.stdin.write(last)
    proc.stdin.close()
    proc.wait()
    print("wrote", out, os.path.getsize(out), "bytes,", len(indices), "frames")


if __name__ == "__main__":
    main()
