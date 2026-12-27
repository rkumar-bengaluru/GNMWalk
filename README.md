# GNMWalk

Turn an ordinary photo or a few seconds of webcam video into a 3D head, on your own laptop, with **Google GNM**.

This repo has the commands and scripts behind my four videos, with the photo and the webcam clip I used, so you can get
the same results first and then try your own face. No graphics card is needed: everything here ran on a laptop's main processor. It isn't real time. Expect minutes, not seconds.

![A video frame, the 3D head made from it, and the avatar it moves](images/result.png)

*Left to right: a frame of a NASA video, the 3D head GNM fitted to it, and GNM's demo avatar copying the face.*

| Episode | What you get | Time on my laptop |
|---|---|---|
| [1. One photo to a 3D head](#episode-1-one-photo-to-a-3d-head) ([video](https://youtu.be/FSM33Z84niQ)) | A head drawn over your photo | 3 to 5 minutes |
| [2. 729 points on a face](#episode-2-729-points-on-a-face) ([video](https://youtu.be/nDuaHauYw3s)) | Points that follow your face through a video | A little over a minute for 50 frames |
| [3. A video to a moving 3D head](#episode-3-a-video-to-a-moving-3d-head) ([video](https://youtu.be/PtDSvOJCDmU)) | A 3D head for every frame, which you can open in Blender | About 28 minutes for 50 frames |
| [4. Your face moves an avatar](#episode-4-your-face-moves-an-avatar) (video coming) | An avatar in Blender that copies your face | A few minutes, after episode 3 |

My laptop: Windows 11, AMD Ryzen 9 5900HX, 32 GB of memory. I haven't run this on a Mac or on Linux; the steps for
those come from GNM's own README. A Mac probably needs an Apple chip (M1 or later): some of the packages GNM uses have
no version for Intel Macs.

## Set up once

**1. Install these programs**

- [Git](https://git-scm.com/downloads)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also fetches the right Python
- ffmpeg. On Windows, in PowerShell: `winget install -e --id Gyan.FFmpeg`. On a Mac, install
  [Homebrew](https://brew.sh), then run `brew install ffmpeg`.
- [Blender 5](https://www.blender.org/download/), for episodes 3 and 4. I used 5.3.

Then close PowerShell or Terminal and open it again, so it finds the new programs. You also need about 10 GB of free
disk space.

**2. Get this repo, and GNM inside it.** Type these in PowerShell on Windows, or in Terminal on a Mac:

```
git clone https://github.com/rkumar-bengaluru/GNMWalk
cd GNMWalk
git clone https://github.com/google/GNM
git -C GNM checkout 69a73d4
uv venv --python 3.12
uv pip install -e "./GNM[predict-all]"
```

`69a73d4` is the version of GNM in the videos. Newer versions may work too, but I haven't tried them.

**3. Give the renderer LLVM**

GNM uses LLVM, a free programming tool, to draw the heads over your photo or video. Episode 1 needs it, and so does the
overlay video in episode 3.

- **Windows**, in PowerShell:

  ```
  winget install -e --id LLVM.LLVM
  $env:DRJIT_LIBLLVM_PATH = "C:\Program Files\LLVM\bin\LLVM-C.dll"
  ```

  The second line lasts until you close the window, so run it again in each new one.

- **Mac:**

  ```
  brew install llvm
  export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"
  ```

- **Linux:** usually nothing to do. If LLVM is missing: `sudo apt-get install libllvm18`.

**4. Make a folder for the results**

```
mkdir out
```

Run every command below from the `GNMWalk` folder; in a new window, go there first with `cd`. The first run
of each downloads its models, 3.4 GB in all, and later runs reuse them.

## The photo and the clip

| File | What it is | Size |
|---|---|---|
| [`samples/photo.jpg`](samples/photo.jpg) | The photo of me from episode 1, 972 x 972 | 0.2 MB |
| [`samples/clip.mp4`](samples/clip.mp4) | Three seconds of me at my webcam, from episodes 2 to 4: 50 frames, 1280 x 720, no sound | 3.4 MB |

The commands below use these two. **To use your own**, copy your photo or video into the `GNMWalk` folder and put its
name in the command instead.

- **Photo:** one face, looking at the camera.
- **Video:** two or three seconds of one face. This keeps the first three seconds of yours and makes them 720 pixels
  high, which needs less memory. Then use `clip.mp4` in place of `samples/clip.mp4`:

  ```
  ffmpeg -i my-video.mp4 -t 3 -vf scale=-2:720 -an clip.mp4
  ```

## Episode 1: one photo to a 3D head

```
uv run python GNM/gnm/prediction/examples/fit_gnm_to_image.py --input samples/photo.jpg --output out/photo-head.png
```

`out/photo-head.png` is the photo with the head drawn over it. The head has the face's shape and expression, but no
hair, beard or skin colour. This is Google's own example, unchanged, and it saves only the picture, not a 3D file.
Episode 3's script saves 3D files.

## Episode 2: 729 points on a face

On a photo:

```
uv run python GNM/gnm/prediction/examples/run_landmarks_on_image.py --input samples/photo.jpg --output out/points.png --landmark_preset edge_xxs
```

Through the video, all 50 frames:

```
uv run python GNM/gnm/prediction/examples/run_landmarks_on_video.py --input samples/clip.mp4 --output out/points.mp4 --landmark_preset edge_xxs --max_frames 50 --fps 16.667
```

`edge_xxs` is the light model, about 33 MB. Leave `--landmark_preset` out to use the large one, about 1.6 GB, which
GNM's README calls more accurate. On my laptop the large one took about a minute on a photo and the light one about
three seconds.

`--fps` is the video's own frame rate: 16.667 for my webcam clip. Phones usually film at 30.

## Episode 3: a video to a moving 3D head

**1. Fit the heads.** This is the long part: about 28 minutes on my laptop. `--max_frames 50` uses the first 50 frames,
which is all of my clip, but under two seconds of a video at 30 frames a second. Leave it out to use a whole clip, which
takes longer:

```
uv run python scripts/fit_video.py --input samples/clip.mp4 --output out/fit.mp4 --max_frames 50
```

You get:

| File | What it is |
|---|---|
| `out/fit.mp4` | The frames it used, with the heads drawn over them |
| `out/fit-meshes.npz` | Every head, for the next steps |
| `out/fit-frame000.obj` and two more | The first, middle and last head. Open them in Blender with File > Import > Wavefront |

Add `--no_render` if you don't want the overlay video. Then you don't need LLVM either.

**2. Draw the heads in Blender**

```
blender -b -P scripts/draw_heads.py -- out/fit-meshes.npz out/heads
ffmpeg -framerate 16.667 -i out/heads/%03d.png -pix_fmt yuv420p out/heads.mp4
```

For your own clip, set `-framerate` to its rate. For a new clip, delete `out/heads` and `out/avatar` first, or old pictures
end up in the new video. To see the heads from the side, add an angle after the folder, for example
`out/heads 35`.

If your computer can't find `blender`, use its full path. On Windows that is usually
`& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"` in PowerShell, and on a Mac
`/Applications/Blender.app/Contents/MacOS/Blender`.

### Why not Google's own video example?

`fit_gnm_to_video.py` in GNM works, but on my laptop it spent 43 minutes finding the face in the first frame of a
larger 1080p clip, and then ran out of its 32 GB of memory while drawing, with nothing saved.
[`scripts/fit_video.py`](scripts/fit_video.py) is a copy of it that uses a faster face detector and a lighter model,
saves the heads before drawing, and draws four frames at a time. The top of the file lists every change.

## Episode 4: your face moves an avatar

Do episode 3 first; this uses its `out/fit-meshes.npz`.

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

The script says the avatar has 64 of the 68 controls. That's expected: this avatar has none of the four for the tongue.

## If something goes wrong

| What you see | What to do |
|---|---|
| An error naming LLVM | Do step 3 of the setup, or add `--no_render` in episode 3 |
| The computer runs out of memory | Use a smaller clip (720 high or less), and add `--render_batch 1` |
| `Could not initialize OptiX` | The graphics card's driver is too old for the renderer. Leave `--render_device` out, and the processor draws |
| It seems stuck | Fitting prints little for many minutes, and even 4 frames took my laptop about 10 minutes |

Still stuck? Open an [issue](https://github.com/rkumar-bengaluru/GNMWalk/issues) with the command and the whole error.

## Good to know

- `samples/` holds my own face. Please use the photo and the clip only to try these steps. The Apache licence below covers
  the scripts, not them.
- For anything else, use your own face, or ask the person first.
- These are small tests on one laptop, not a benchmark.
- GNM is by Google: [code](https://github.com/google/GNM) and [paper](https://arxiv.org/abs/2607.23687), under the
  Apache 2.0 licence. This isn't a Google project.
- `scripts/fit_video.py` is a changed copy of Google's example and keeps its notice. `scripts/to_openxr.py` follows
  GNM's notebook. The scripts are under the same [Apache 2.0 licence](LICENSE).
- The picture above starts from *Astronaut Moments: Loral O'Hara*, a NASA video in the public domain, from
  [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Astronaut_Moments-_Loral_O%E2%80%99Hara.webm).
