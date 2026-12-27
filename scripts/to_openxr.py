"""Turns the heads saved by fit_video.py into the 68 OpenXR face controls, one set per frame.

  python scripts/to_openxr.py out/fit-meshes.npz out/weights.json

It follows "Map fitted video expressions to OpenXR" in GNM's notebook, gnm/prediction/demos/gnm_prediction_demo.ipynb
(Apache-2.0), and also saves how the neck and head turn, for an avatar's bones.
"""
import json
import sys

import numpy as np
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import animation_signal_postprocessor as post
from scipy.spatial.transform import Rotation

V4 = gnm_numpy.GNMMajorVersion.V4
meshes, output = sys.argv[1], sys.argv[2]
data = np.load(meshes)
expression = data["expression"].astype(np.float32)
rotations = data["rotations"].astype(np.float32)
joints = list(data["joint_names"])
if len(expression) < 2:
    sys.exit("to_openxr: needs at least two frames")

converter = openxr_conversion.OpenXRConversion.from_remote(version=V4)
raw = converter.pca_to_openxr(
    expression,
    left_eye_rotation=rotations[:, joints.index("left_eye")],
    right_eye_rotation=rotations[:, joints.index("right_eye")],
)
steps = [post.SelectiveSmoothingPostprocessor(), post.TonguePostprocessor(), post.EyeWinkPostprocessor()]
weights = []
for frame in np.asarray(raw):
    for step in steps:
        frame = step.postprocess(frame)
    weights.append(np.asarray(frame, dtype=float))
weights = np.stack(weights)

# Each joint's turn away from its average in the clip: the avatar faces the camera and copies the movement.
bones = {}
for name in ("neck", "head"):
    turn = Rotation.from_rotvec(rotations[:, joints.index(name)])
    bones[name] = (turn.mean().inv() * turn).as_rotvec().round(4).tolist()

names = list(gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD).expression_names)
with open(output, "w") as file:
    json.dump({"names": names, "frames": weights.round(4).tolist(), "bones": bones}, file)
peak = weights.max(0)
print(f"to_openxr: {weights.shape[0]} frames x {weights.shape[1]} controls saved to {output}")
print("to_openxr: strongest:", ", ".join(f"{names[i]} {peak[i]:.2f}" for i in np.argsort(-peak)[:5]))
