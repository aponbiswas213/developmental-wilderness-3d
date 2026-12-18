"""Build the 3D wilderness in Blender from the shared world specification.

Usage (headless):
  blender -b --python build_scene.py -- world_spec.json out_dir [trajectory.json]

Creates in out_dir:
  wilderness.blend   editable Blender scene (terrain, water, forest, ...)
  wilderness.glb     glTF export for web/3D viewers
  render_overview.png, render_agent.png   EEVEE renders

The terrain mesh, entity positions and agent trajectory are exactly the
ones the RL environment uses — Blender is the 3D visualisation/authoring
layer, the Gymnasium environment is the learning layer.
"""
import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec_path, out_dir = argv[0], argv[1]
traj_path = argv[2] if len(argv) > 2 else None
os.makedirs(out_dir, exist_ok=True)
with open(spec_path) as f:
    spec = json.load(f)

# --- clean scene ---------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
# Cycles CPU: reliable headless (EEVEE needs a GPU/EGL context)
scene.render.engine = "CYCLES"
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.cycles.device = "CPU"
scene.render.resolution_x = 1024
scene.render.resolution_y = 640

W = spec["world_size"]
GRID = spec["grid"]
height = spec["height"]
moisture = spec["moisture"]
water_level = spec["water_level"]


def material(name, color, roughness=0.9, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.surface_render_method = "DITHERED" if hasattr(
            mat, "surface_render_method") else mat.blend_method
    return mat


MAT = {
    "trunk": material("trunk", (0.32, 0.20, 0.12)),
    "canopy": material("canopy", (0.10, 0.38, 0.16)),
    "berry_bush": material("berry_bush", (0.16, 0.45, 0.20)),
    "berry": material("berry", (0.85, 0.15, 0.45), roughness=0.4),
    "mushroom": material("mushroom", (0.80, 0.12, 0.10), roughness=0.5),
    "rock": material("rock", (0.42, 0.45, 0.50)),
    "shelter": material("shelter", (0.25, 0.27, 0.32)),
    "rabbit": material("rabbit", (0.92, 0.92, 0.94)),
    "predator": material("predator", (0.13, 0.14, 0.18)),
    "agent": material("agent", (0.10, 0.35, 0.95), roughness=0.35),
    "water": material("water", (0.05, 0.35, 0.75), roughness=0.15, alpha=0.82),
    "path": material("path", (0.95, 0.55, 0.10), roughness=0.5),
}


def biome_color(z, m):
    if z < water_level + 0.4:
        return (0.76, 0.70, 0.50)          # shore sand
    if z > water_level + 9:
        return (0.45, 0.46, 0.48)          # rock highland
    if m > 0.62:
        return (0.13, 0.42, 0.20)          # forest floor
    if m < 0.36:
        return (0.72, 0.64, 0.40)          # dry grassland
    return (0.35, 0.62, 0.30)              # grass


# --- terrain mesh with vertex colours ------------------------------------
verts, faces, colors = [], [], []
step = W / (GRID - 1)
for r in range(GRID):
    for c in range(GRID):
        verts.append((c * step - W / 2, r * step - W / 2, height[r][c]))
        colors.append((*biome_color(height[r][c], moisture[r][c]), 1.0))
for r in range(GRID - 1):
    for c in range(GRID - 1):
        a = r * GRID + c
        faces.append((a, a + 1, a + GRID + 1, a + GRID))
mesh = bpy.data.meshes.new("terrain")
mesh.from_pydata(verts, [], faces)
mesh.update()
terrain = bpy.data.objects.new("Terrain", mesh)
scene.collection.objects.link(terrain)
color_attr = mesh.color_attributes.new(name="biome", type="FLOAT_COLOR",
                                       domain="POINT")
for i, col in enumerate(colors):
    color_attr.data[i].color = col
tmat = bpy.data.materials.new("terrain_biomes")
tmat.use_nodes = True
nodes, links = tmat.node_tree.nodes, tmat.node_tree.links
vc = nodes.new("ShaderNodeVertexColor")
vc.layer_name = "biome"
links.new(vc.outputs["Color"],
          nodes["Principled BSDF"].inputs["Base Color"])
terrain.data.materials.append(tmat)

# --- water plane ----------------------------------------------------------
bpy.ops.mesh.primitive_plane_add(size=W, location=(0, 0, water_level))
water = bpy.context.active_object
water.name = "RiverWater"
water.data.materials.append(MAT["water"])

# --- entities -------------------------------------------------------------
def to_blender(x, y, z):
    return (x - W / 2, y - W / 2, z)


def add_tree(x, y, z, i):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=2.2,
                                        location=to_blender(x, y, z + 1.1))
    trunk = bpy.context.active_object
    trunk.name = f"tree_trunk_{i}"
    trunk.data.materials.append(MAT["trunk"])
    bpy.ops.mesh.primitive_cone_add(radius1=1.7, radius2=0.2, depth=4.2,
                                    location=to_blender(x, y, z + 4.2))
    canopy = bpy.context.active_object
    canopy.name = f"tree_canopy_{i}"
    canopy.data.materials.append(MAT["canopy"])


def add_sphere(name, x, y, z, radius, mat, scale_z=1.0):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius,
                                         location=to_blender(x, y, z))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale.z = scale_z
    obj.data.materials.append(mat)
    return obj


counters = {}
for e in spec["entities"]:
    kind = e["kind"]
    counters[kind] = counters.get(kind, 0) + 1
    i = counters[kind]
    x, y, z = e["x"], e["y"], e["z"]
    if kind == "tree":
        add_tree(x, y, z, i)
    elif kind == "berry":
        add_sphere(f"berry_bush_{i}", x, y, z + 0.7, 0.9, MAT["berry_bush"], 0.75)
        for j, (dx, dy) in enumerate([(0.6, 0.3), (-0.5, 0.5), (0.1, -0.7)]):
            add_sphere(f"berry_{i}_{j}", x + dx, y + dy, z + 1.0, 0.16, MAT["berry"])
    elif kind == "mushroom":
        add_sphere(f"mushroom_{i}", x, y, z + 0.35, 0.45, MAT["mushroom"], 0.6)
    elif kind == "rock":
        bpy.ops.mesh.primitive_ico_sphere_add(radius=1.3, subdivisions=1,
                                              location=to_blender(x, y, z + 0.6))
        rock = bpy.context.active_object
        rock.name = f"rock_{i}"
        rock.scale = (1.2, 0.9, 0.75)
        rock.data.materials.append(MAT["rock"])
    elif kind == "shelter":
        bpy.ops.mesh.primitive_ico_sphere_add(radius=3.0, subdivisions=2,
                                              location=to_blender(x, y, z + 0.4))
        cave = bpy.context.active_object
        cave.name = f"shelter_cave_{i}"
        cave.scale = (1.3, 1.1, 0.8)
        cave.data.materials.append(MAT["shelter"])
    elif kind == "rabbit":
        add_sphere(f"rabbit_{i}", x, y, z + 0.35, 0.42, MAT["rabbit"], 0.8)
    elif kind == "predator":
        body = add_sphere(f"predator_{i}", x, y, z + 0.8, 0.85,
                          MAT["predator"], 0.75)
        body.scale.x = 1.5

# --- agent + trajectory ---------------------------------------------------
trajectory = []
if traj_path and os.path.exists(traj_path):
    with open(traj_path) as f:
        trajectory = json.load(f)
spawn = spec["spawn"]
agent_pos = (trajectory[-1]["x"], trajectory[-1]["y"], trajectory[-1]["z"]) \
    if trajectory else (spawn[0], spawn[1], 0)
# terrain height at spawn from spec grid
def spec_height(x, y):
    gx = min(GRID - 1, max(0, int(x / W * (GRID - 1))))
    gy = min(GRID - 1, max(0, int(y / W * (GRID - 1))))
    return height[gy][gx]

az = spec_height(agent_pos[0], agent_pos[1])
add_sphere("Agent", agent_pos[0], agent_pos[1], az + 0.9, 0.8, MAT["agent"], 1.15)

if len(trajectory) > 1:
    curve = bpy.data.curves.new("agent_path", type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.18
    spline = curve.splines.new("POLY")
    pts = trajectory[::max(1, len(trajectory) // 400)]
    spline.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        bx, by, bz = to_blender(p["x"], p["y"], spec_height(p["x"], p["y"]) + 0.5)
        spline.points[i].co = (bx, by, bz, 1.0)
    path_obj = bpy.data.objects.new("AgentPath", curve)
    scene.collection.objects.link(path_obj)
    path_obj.data.materials.append(MAT["path"])

# --- sun, sky, cameras -----------------------------------------------------
bpy.ops.object.light_add(type="SUN", location=(60, -40, 120))
sun = bpy.context.active_object
sun.data.energy = 4.5
sun.rotation_euler = (math.radians(48), math.radians(12), math.radians(-35))
world = bpy.data.worlds.new("sky")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.72, 0.92, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
scene.world = world


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render(name, location, target, lens=35):
    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.active_object
    cam.data.lens = lens
    cam.data.clip_end = 1000
    look_at(cam, target)
    scene.camera = cam
    scene.render.filepath = os.path.join(out_dir, name)
    bpy.ops.render.render(write_still=True)
    return cam


render("render_overview.png", (0, -185, 150), (0, 10, 0), lens=32)
ax, ay = agent_pos[0] - W / 2, agent_pos[1] - W / 2
render("render_agent.png", (ax + 26, ay - 30, az + 20), (ax, ay, az + 1), lens=40)

# --- save .blend + glTF ----------------------------------------------------
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "wilderness.blend"))
try:
    bpy.ops.export_scene.gltf(filepath=os.path.join(out_dir, "wilderness.glb"),
                              export_format="GLB")
except Exception as exc:
    print("glTF export failed:", exc)
print("BLENDER_BUILD_OK entities:", counters,
      "trajectory_points:", len(trajectory))
