# GNMWalk

Turn a photo or a few seconds of webcam video into a 3D head, on your own laptop, with **Google GNM**.

![A frame of my webcam clip, the 3D head made from it, and the avatar it moves](images/result.png)

*Left to right: a frame of my webcam clip, the 3D head made from it, and Google's demo avatar copying my face.*

These are the steps and scripts behind [my four videos](https://www.youtube.com/playlist?list=PLLBMMJhCU6PA), with the photo and clip I used. Get the same result first, then
[try your own face](#use-your-own-photo-or-video).

| Episode | What you get | Time on my laptop |
|---|---|---|
| [1. One photo to a 3D head](#episode-1-one-photo-to-a-3d-head) ([video](https://youtu.be/FSM33Z84niQ)) | A 3D head drawn over the photo | 3 to 5 minutes |
| [2. 729 points on a face](#episode-2-729-points-on-a-face) ([video](https://youtu.be/nDuaHauYw3s)) | Points that follow the face through a video | A little over a minute |
| [3. A video to a moving 3D head](#episode-3-a-video-to-a-moving-3d-head) ([video](https://youtu.be/PtDSvOJCDmU)) | A 3D head for every frame, to open in Blender | About 28 minutes |
| [4. Your face moves an avatar](#episode-4-your-face-moves-an-avatar) ([video](https://youtu.be/ThJ4XoXhoDU)) | An avatar in Blender that copies the face | A few minutes, after episode 3 |

You don't need a graphics card, but it isn't real time. I ran everything on Windows 11 with an AMD Ryzen 9 5900HX and
32 GB of memory. I haven't tried a Mac or Linux: those steps come from GNM's own README.

## Set up once

You need about 10 GB of free disk space. On a Mac, you probably need an Apple chip (M1 or later).

**1. Install four programs**

| Program | How |
|---|---|
| Git | [Download](https://git-scm.com/downloads) |
| uv, which runs the Python scripts | [Instructions](https://docs.astral.sh/uv/getting-started/installation/) |
| ffmpeg | Windows: `winget install -e --id Gyan.FFmpeg`. Mac: install [Homebrew](https://brew.sh), then `brew install ffmpeg` |
| Blender 5, for episodes 3 and 4 | [Download](https://www.blender.org/download/). I used 5.3 |

Then open a **new** PowerShell window (on a Mac, a new Terminal window), so it finds them. Type every command in this
guide there.

**2. Download this repo and GNM**

```
git clone https://github.com/rkumar-bengaluru/GNMWalk
cd GNMWalk
git clone https://github.com/google/GNM
git -C GNM checkout 69a73d4
uv venv --python 3.12
uv pip install -e "./GNM[predict-all]"
mkdir out
```

`69a73d4` is the version of GNM in the videos.

**3. Install LLVM**, which GNM uses to draw the head over your photo or video.

Windows:

```
winget install -e --id LLVM.LLVM
$env:DRJIT_LIBLLVM_PATH = "C:\Program Files\LLVM\bin\LLVM-C.dll"
```

Mac:

```
brew install llvm
export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"
```

Linux: it is usually there already. If not, run `sudo apt-get install libllvm18`.

**Each time you open a new window**, go back to the `GNMWalk` folder with `cd`, and on Windows or a Mac run the
`DRJIT_LIBLLVM_PATH` line again.

The first runs are slower, because they download GNM's models: 3.4 GB in all, once.

## Episode 1: one photo to a 3D head

```
uv run python GNM/gnm/prediction/examples/fit_gnm_to_image.py --input samples/photo.jpg --output out/photo-head.png
```

Open `out/photo-head.png`: the photo with the head drawn over it. The head has the face's shape and expression, but no
hair, beard or skin colour. This is Google's own example, unchanged. It saves a picture only; episode 3 saves 3D files.

## Episode 2: 729 points on a face

On the photo:

```
uv run python GNM/gnm/prediction/examples/run_landmarks_on_image.py --input samples/photo.jpg --output out/points.png --landmark_preset edge_xxs
```

Through the video:

```
uv run python GNM/gnm/prediction/examples/run_landmarks_on_video.py --input samples/clip.mp4 --output out/points.mp4 --landmark_preset edge_xxs --max_frames 50 --fps 16.667
```

Open `out/points.png` and `out/points.mp4`. `edge_xxs` is GNM's light model, 33 MB. Leave `--landmark_preset edge_xxs`
out to use the large one, 1.6 GB, which GNM's README calls more accurate. It is much slower.

## Episode 3: a video to a moving 3D head

**1. Make the heads.** This is the long part, about 28 minutes for these 50 frames:

```
uv run python scripts/fit_video.py --input samples/clip.mp4 --output out/fit.mp4 --max_frames 50
```

| You get | What it is |
|---|---|
| `out/fit.mp4` | The video with the heads drawn over it |
| `out/fit-frame000.obj` and two more | The first, middle and last head, as 3D files. In Blender: File > Import > Wavefront |
| `out/fit-meshes.npz` | All the heads, for the next steps |

**2. Draw them in Blender**

```
blender -b -P scripts/draw_heads.py -- out/fit-meshes.npz out/heads
ffmpeg -framerate 16.667 -i out/heads/%03d.png -pix_fmt yuv420p out/heads.mp4
```

Open `out/heads.mp4`. To see the heads from the side, add an angle and use another folder: `out/side 35` in place of
`out/heads`.

If the computer can't find `blender`, use its full path:

- Windows: `& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"`
- Mac: `/Applications/Blender.app/Contents/MacOS/Blender`

## Episode 4: your face moves an avatar

Do episode 3 first.

**1. Turn the heads into avatar controls.** OpenXR is a standard with 68 controls for a face, such as "jaw open":

```
uv run python scripts/to_openxr.py out/fit-meshes.npz out/weights.json
```

**2. Download Google's demo avatar**,
[avatar1.glb](https://github.com/google/GNM/releases/download/openxr-avatars-v1/avatar1.glb), into the `GNMWalk` folder.

**3. Move it**

```
blender -b -P scripts/drive_avatar.py -- avatar1.glb out/weights.json out/avatar
ffmpeg -framerate 16.667 -i out/avatar/%03d.png -pix_fmt yuv420p out/avatar.mp4
```

Open `out/avatar.mp4`. The script says the avatar has 64 of the 68 controls. That's expected: it has none of the four
for the tongue.

## Use your own photo or video

Use your own face, or ask the person first.

**A photo:** one face, looking at the camera. Copy it into the `GNMWalk` folder and put its name in place of
`samples/photo.jpg`.

**A video:** two or three seconds of one face.

1. Copy it into the `GNMWalk` folder, then cut it to three seconds and make it smaller:

   ```
   ffmpeg -i my-video.mp4 -t 3 -vf scale=-2:720 -an clip.mp4
   ```

2. Put `clip.mp4` in place of `samples/clip.mp4`.
3. Put your video's frame rate in place of `16.667`. Phones usually film at 30.
4. `--max_frames 50` stops after 50 frames, under two seconds at 30 frames a second. Leave it out to use the whole clip,
   which takes longer.
5. Delete `out/heads` and `out/avatar` before you draw a new clip, or old pictures end up in the new video.

## If something goes wrong

| What you see | What to do |
|---|---|
| An error about LLVM | Run the `DRJIT_LIBLLVM_PATH` line from the setup again. In episode 3 you can also add `--no_render`, which skips `out/fit.mp4` and doesn't need LLVM |
| It seems stuck | Making the heads prints little for many minutes. Even 4 frames took my laptop about 10 minutes |
| The computer runs out of memory | Use a smaller video, and add `--render_batch 1` in episode 3 |

Still stuck? Open an [issue](https://github.com/rkumar-bengaluru/GNMWalk/issues) with the command and the whole error.

## About the scripts

| Script | What it does |
|---|---|
| [`fit_video.py`](scripts/fit_video.py) | Makes a 3D head for every frame of a video |
| [`draw_heads.py`](scripts/draw_heads.py) | Draws those heads in Blender |
| [`to_openxr.py`](scripts/to_openxr.py) | Turns them into avatar controls, following GNM's notebook |
| [`drive_avatar.py`](scripts/drive_avatar.py) | Moves the avatar in Blender |

`fit_video.py` is a changed copy of Google's `fit_gnm_to_video.py`. On my laptop the original took 43 minutes to find
the face in a larger clip, then ran out of memory with nothing saved. The copy uses a faster face finder and a lighter
model, and saves the heads before drawing. The top of the file lists every change.

## Licence and credits

- GNM is by Google: [code](https://github.com/google/GNM) and [paper](https://arxiv.org/abs/2607.23687). This isn't a
  Google project.
- The scripts are under the [Apache 2.0 licence](LICENSE), the same as GNM.
- The photo, the clip and the picture at the top show my own face. Please use them only to try these steps. The licence
  doesn't cover them.
- The times are from one laptop and a few short clips. They aren't a benchmark.
