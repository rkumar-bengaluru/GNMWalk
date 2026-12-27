"""Draws the 3D heads saved by fit_video.py as clay in Blender, one picture per frame.

  blender -b -P scripts/draw_heads.py -- <meshes.npz> <output folder> [degrees to turn round the head]
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
meshes, out = os.path.abspath(args[0]), os.path.abspath(args[1])
turn = math.radians(float(args[2])) if len(args) > 2 else 0.0
data = np.load(meshes)
frames, triangles = data["vertices"].astype(np.float32), data["triangles"]
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# One mesh; each frame only moves its points.
mesh = bpy.data.meshes.new("head")
mesh.from_pydata(frames[0].tolist(), [], triangles.tolist())
mesh.update()
for face in mesh.polygons:
    face.use_smooth = True
head = bpy.data.objects.new("head", mesh)
scene.collection.objects.link(head)
clay = bpy.data.materials.new("clay")
shader = clay.node_tree.nodes.get("Principled BSDF") if clay.node_tree else None
if shader:
    shader.inputs["Base Color"].default_value = (0.80, 0.62, 0.52, 1)
    shader.inputs["Roughness"].default_value = 0.5
mesh.materials.append(clay)

# GNM's y axis points down and z away from the camera; Blender's camera looks along -z with y up.
head.rotation_euler = (math.pi, 0, 0)
bpy.context.view_layer.update()

# The camera stays in front of the first frame's head, or goes round it by the angle given.
points = [head.matrix_world @ Vector(v) for v in frames[0][::50]]
centre = sum(points, Vector()) / len(points)
distance = float(np.ptp(frames[0], axis=0).max()) * 2.6
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.lens = 50
camera.location = centre + Vector((distance * math.sin(turn), 0, distance * math.cos(turn)))
camera.rotation_euler = (0, turn, 0)
scene.collection.objects.link(camera)
scene.camera = camera

for direction, energy in (((1, 1, 2), 3.0), ((-2, 0.5, 1), 1.5)):
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = energy
    sun.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(sun)
scene.world = bpy.data.worlds.new("world")
scene.world.color = (0.05, 0.05, 0.06)

scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 960, 540
for number, vertices in enumerate(frames):
    mesh.vertices.foreach_set("co", vertices.ravel())
    mesh.update()
    scene.render.filepath = os.path.join(out, f"{number:03d}.png")
    bpy.ops.render.render(write_still=True)
print(f"draw_heads: drew {len(frames)} heads in {out}")
