# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Fits a 3D GNM Head to a video with Fitter (FirstOrderFitter).

Example usage:
  python scripts/fit_video.py --input samples/clip.mp4 --output out/fit.mp4 --max_frames 50
"""
# This file was changed. It is a copy of gnm/prediction/examples/fit_gnm_to_video.py from https://github.com/google/GNM
# at commit 69a73d4, with these changes so that it finishes on an ordinary laptop:
#   - --detector chooses the face detector. "iterative" is the default here; the original always uses the slower
#     sliding window.
#   - --landmark_preset starts at the light model, edge_xxs, instead of vit_large.
#   - The 3D heads are saved (<output>-meshes.npz and three .obj files) before anything is drawn.
#   - --no_render stops there. --render_device and --render_batch set how the overlay video is drawn.
#   - --fps defaults to the input video's own frame rate.
#   - It checks at the start that the overlay can be drawn, not after the long fit.

from collections.abc import Sequence
import fractions
import math
import subprocess
import time

from absl import app
from absl import flags
from absl import logging
from etils import epath
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import mediapy as media
import mitsuba
import numpy as np

_DEFAULT_INPUT = 'video/set_01/clip_01.mp4'
_DEFAULT_OUTPUT = 'fit.mp4'
_SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {'.avi', '.mkv', '.mov', '.mp4'}
)

_INPUT = flags.DEFINE_string(
    'input',
    _DEFAULT_INPUT,
    'Path to a video file or a sample name.',
)
_OUTPUT = flags.DEFINE_string(
    'output',
    _DEFAULT_OUTPUT,
    'Output path for the fitted GNM Head mesh overlay video.',
)
_LANDMARK_PRESET = flags.DEFINE_enum(
    'landmark_preset',
    catalog.LandmarkModelPreset.EDGE_XXS.value,
    [preset.value for preset in catalog.LandmarkModelPreset],
    'GLR (LandmarkModel) preset to load.',
)
_GMR_PRESET = flags.DEFINE_enum(
    'gmr_preset',
    catalog.GMRModelPreset.VIT_LARGE.value,
    [preset.value for preset in catalog.GMRModelPreset],
    'GMR (GMRModel) preset to load.',
)
_MAX_FRAMES = flags.DEFINE_integer(
    'max_frames',
    None,
    'Optional cap on the number of video frames to read.',
)
_FPS = flags.DEFINE_float(
    'fps',
    None,
    'Frame rate of the output video (default: the same as the input).',
)
_DETECTOR = flags.DEFINE_enum(
    'detector',
    'iterative',
    ['iterative', 'sliding'],
    'Face detector for the first frame. The sliding window is much slower.',
)
_NO_RENDER = flags.DEFINE_bool(
    'no_render', False, 'Stop after saving the 3D heads.'
)
_RENDER_DEVICE = flags.DEFINE_enum(
    'render_device', 'CPU', ['CPU', 'GPU', 'AUTO'], 'What draws the overlay.'
)
_RENDER_BATCH = flags.DEFINE_integer(
    'render_batch', 4, 'Frames drawn at once. More frames need more memory.'
)
_START = time.time()


def _progress(what: str) -> None:
  print(f'fit_video: {what} ({time.time() - _START:.0f} s)', flush=True)


def _input_fps(path: str) -> float:
  """Returns the video's own frame rate, read with ffprobe (part of ffmpeg)."""
  command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0']
  command += ['-show_entries', 'stream=avg_frame_rate', '-of', 'csv=p=0', path]
  try:
    answer = subprocess.run(command, capture_output=True, text=True, check=True)
    return float(fractions.Fraction(answer.stdout.strip().strip(',')))
  except (OSError, subprocess.CalledProcessError, ValueError, ZeroDivisionError):
    raise SystemExit(
        f'fit_video: cannot read the frame rate of {path}. Check the file and'
        ' that ffmpeg is installed, or give the rate, for example --fps 30.'
    ) from None


def _check_renderer() -> None:
  """Stops now, not after the long fit, when the overlay cannot be drawn."""
  if _NO_RENDER.value or _RENDER_DEVICE.value != 'CPU':
    return
  try:
    mitsuba.set_variant('llvm_ad_rgb')
  except ImportError:
    raise SystemExit(
        'fit_video: LLVM was not found, and drawing the overlay video needs it.'
        ' See "Give the renderer LLVM" in the README, or add --no_render to'
        ' save only the 3D heads.'
    ) from None


def _save_meshes(gnm_np, fitted_parameters, num_frames, output_path) -> None:
  """Saves every fitted head as arrays, and three of them as .obj files."""
  vertices = gnm_mesh._evaluate_posed_vertices(  # pylint: disable=protected-access
      gnm_np=gnm_np,
      gnm_parameters=fitted_parameters.gnm,
      num_people=1,
      num_frames=num_frames,
      batch_size=8,
  )
  vertices = np.asarray(vertices)[0]  # (frames, vertices, 3)
  triangles = np.asarray(gnm_np.triangles)
  parameters = fitted_parameters.gnm.broadcast_to((1, num_frames, 1))
  output_path.parent.mkdir(parents=True, exist_ok=True)
  base = str(output_path.with_suffix(''))
  np.savez_compressed(
      base + '-meshes.npz',
      vertices=vertices,
      triangles=triangles,
      expression=np.asarray(parameters.expression.value)[0, :, 0],
      rotations=np.asarray(parameters.rotations.value)[0, :, 0],
      identity=np.asarray(parameters.identity.value)[0, 0, 0],
      joint_names=np.asarray(list(gnm_np.joint_names)),
  )
  for frame in sorted({0, num_frames // 2, num_frames - 1}):
    with open(f'{base}-frame{frame:03d}.obj', 'w') as file:
      # GNM's y axis points down; turned here so the head opens upright.
      file.writelines(
          f'v {x:.6f} {-y:.6f} {-z:.6f}\n' for x, y, z in vertices[frame]
      )
      file.writelines(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in triangles)
  _progress(f'saved {len(vertices)} heads to {base}-meshes.npz')


def main(argv: Sequence[str]) -> None:
  """Fits a 3D GNM Head to a video using the default Fitter preset."""
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  input_value = _INPUT.value
  if not input_value or input_value != input_value.strip():
    raise ValueError(
        '--input must be a non-empty file path or sample name without leading'
        f' or trailing whitespace, got {input_value!r}.'
    )
  input_path = epath.Path(input_value)
  if input_value.endswith(('/', '\\')) or (
      input_path.exists() and input_path.is_dir()
  ):
    raise ValueError(
        '--input must be a file path or sample name, got directory'
        f' {input_value!r}.'
    )
  output_value = _OUTPUT.value
  if not output_value or output_value != output_value.strip():
    raise ValueError(
        '--output must be a non-empty file path without leading or trailing'
        f' whitespace, got {output_value!r}.'
    )
  output_path = epath.Path(output_value)
  if output_value.endswith(('/', '\\')) or (
      output_path.exists() and output_path.is_dir()
  ):
    raise ValueError(
        f'--output must be a file path, got directory {output_value!r}.'
    )
  if output_path.suffix.lower() not in _SUPPORTED_VIDEO_EXTENSIONS:
    supported = ', '.join(sorted(_SUPPORTED_VIDEO_EXTENSIONS))
    raise ValueError(
        f'--output must use a supported video extension ({supported}), got'
        f' {output_value!r}.'
    )
  for ancestor in output_path.parents:
    if ancestor.exists():
      if not ancestor.is_dir():
        raise ValueError(
            f'--output parent path is not a directory: {str(ancestor)!r}'
            f' (from {output_value!r}).'
        )
      break
  if _MAX_FRAMES.value is not None and _MAX_FRAMES.value <= 0:
    raise ValueError(f'--max_frames must be positive, got {_MAX_FRAMES.value}.')
  if _FPS.value is not None and (
      not math.isfinite(_FPS.value) or _FPS.value <= 0.0
  ):
    raise ValueError(f'--fps must be finite and positive, got {_FPS.value}.')

  _check_renderer()
  fps = _FPS.value or (None if _NO_RENDER.value else _input_fps(input_value))

  # 1. Load video frames.
  sample = sample_data_loader.load_sample(
      input_value, max_frames=_MAX_FRAMES.value
  )
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_VIDEO:
    raise ValueError(
        f'Expected a video input, got scenario {sample.scenario.value!r}.'
    )
  num_frames, height, width = sample.images.shape[:3]
  logging.info(
      'Loaded %d video frames (width=%d, height=%d).',
      num_frames,
      width,
      height,
  )

  # 2. Load GLR, GMR, and GNM Head models.
  logging.info(
      'Loading GLR (%r), GMR (%r), and GNM Head models...',
      _LANDMARK_PRESET.value,
      _GMR_PRESET.value,
  )
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset(_LANDMARK_PRESET.value),
  )
  gmr_model = gmr.GMRModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.GMRModelPreset(_GMR_PRESET.value),
      signature='inference_with_camera_to_image',
  )
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM,
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

  # 3. Build and run the default video fitting pipeline.
  _progress(f'models loaded, fitting {num_frames} frames; this is the long part')
  if _DETECTOR.value == 'iterative':
    detector = iterative_detector.IterativeDetector(model=landmark_model)
  else:
    detector = sliding_window_detector.SlidingWindowDetector(
        model=landmark_model
    )
  tracker = landmark_tracker.LandmarkTracker(
      model=landmark_model,
      detector=detector,
      verbose=True,
  )
  builder = collection_builder.CollectionBuilder.from_scenario(
      scenario.Scenario.SINGLE_PERSON_VIDEO,
      gnm_np=gnm_np,
      image_processor=sample.image_processor,
  )
  fitter = first_order_fitter.FirstOrderFitter(
      stages=presets.video_preset(),
      forward_fn=lambda parameters, collection: (
          forward.landmark_fitting_forward(
              gnm_jnp=gnm_jnp,
              parameters=parameters,
              collection=collection,
          )
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=True,
  )
  pipeline = pipeline_module.ProcessorPipeline(
      processors=(
          # builder.processors[0] loads the video frames first.
          builder.processors[0],
          box_processor.DetectorTrackerBoxProcessor(tracker=tracker),
          landmarks_processor.DenseLandmarksProcessor(
              model=landmark_model, refinement_steps=1
          ),
          # *builder.processors[1:] seeds default GNM and camera parameters.
          *builder.processors[1:],
          landmark_weights.OutOfFrameWeightsProcessor(),
          intrinsics.IntrinsicsFromImageSizeProcessor(),
          gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
          pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
          fitter,
      )
  )
  logging.info('Running video GNM Head fitting...')
  observations, fitted_parameters = pipeline.process(
      collection_module.Collection(),
      parameters_module.FittingParameters(),
  )

  _progress('fitting done')
  _save_meshes(gnm_np, fitted_parameters, num_frames, output_path)
  if _NO_RENDER.value:
    return

  # 4. Render fitted GNM Head meshes onto the video frames and save.
  logging.info('Rendering fitted GNM Head video with Mitsuba...')
  visualizer = gnm_mesh.GNMMeshVisualizer(
      gnm_np=gnm_np,
      device=gnm_mesh.RenderDevice[_RENDER_DEVICE.value],
      batch_size=_RENDER_BATCH.value,
  )
  try:
    rendered = visualizer.visualize(observations, fitted_parameters)
  finally:
    visualizer.close()
  # rendered has shape (people, frames, views, height, width, 3).
  media.write_video(
      str(output_path), np.asarray(rendered[0, :, 0]),
      fps=fps
  )
  saved_path = (
      output_path if output_path.is_absolute() else output_path.resolve()
  )
  print(f'Saved fitted GNM Head mesh overlay video to {saved_path}')


if __name__ == '__main__':
  app.run(main)
