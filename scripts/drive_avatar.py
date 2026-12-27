"""Moves GNM's demo avatar in Blender with the controls saved by to_openxr.py, one picture per frame.

  blender -b -P scripts/drive_avatar.py -- <avatar1.glb> <weights.json> <output folder>

The object and bone names below are those of GNM's demo avatar; another avatar needs its own.
"""
import json
import os
import sys

import bpy
from mathutils import Quaternion, Vector

MESH, SKELETON = "avatar_mesh", "OpenXRHeadSkin"
BONES = {"neck": "cn_neckBase_jnt", "head": "cn_head_jnt"}

avatar, weights, out = (os.path.abspath(a) for a in sys.argv[sys.argv.index("--") + 1:][:3])
with open(weights) as file:
    data = json.load(file)
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=avatar)
scene = bpy.context.scene
body = bpy.data.objects[MESH]
for thing in bpy.data.objects:
    if thing.name.startswith("Icosphere"):  # the importer's bone markers
        thing.hide_render = True

shapes = {key.name.lower(): key for key in body.data.shape_keys.key_blocks}
controls = [shapes.get(name.replace("_", "").lower()) for name in data["names"]]
missing = [name for name, control in zip(data["names"], controls) if control is None]
print(f"drive_avatar: the avatar has {len(controls) - len(missing)} of {len(controls)} controls; missing: {missing}")

# The camera looks at the head: the top 16% of the avatar.
bpy.context.view_layer.update()
points = [body.matrix_world @ v.co for v in body.data.vertices]
top, bottom = max(p.z for p in points), min(p.z for p in points)
face = [p for p in points if p.z > top - 0.16 * (top - bottom)]
low = Vector([min(p[i] for p in face) for i in range(3)])
high = Vector([max(p[i] for p in face) for i in range(3)])
size = max(high - low)
target = (low + high) / 2 - Vector((0, 0, 0.3 * size))
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.lens = 60
camera.location = target + Vector((0, -size * 5.2, 0))
camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(camera)
scene.camera = camera
for position, energy in (((-1, -2, 2), 3.5), ((2, -1, 1), 1.5), ((0, 2, 2), 2.0)):
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = energy
    sun.rotation_euler = (-Vector(position)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
scene.world = bpy.data.worlds.new("world")
scene.world.color = (0.06, 0.07, 0.09)
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 960, 540

skeleton = bpy.data.objects.get(SKELETON)
pose = {name: skeleton.pose.bones[bone] for name, bone in BONES.items()} if skeleton else {}
for bone in pose.values():
    bone.rotation_mode = "QUATERNION"


def quaternion(rotation):
    vector = Vector(rotation)
    return Quaternion(vector.normalized(), vector.length) if vector.length > 1e-8 else Quaternion()


for number, values in enumerate(data["frames"]):
    for control, value in zip(controls, values):
        if control is not None:
            control.value = value
    for name, bone in pose.items():
        bone.rotation_quaternion = quaternion(data["bones"][name][number])
    scene.render.filepath = os.path.join(out, f"{number:03d}.png")
    bpy.ops.render.render(write_still=True)
print(f"drive_avatar: drew {len(data['frames'])} frames in {out}")
