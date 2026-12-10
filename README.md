# Traffic Counter: count vehicles in video with OpenCV

Counts vehicles crossing a line in a video, per direction. Detects moving objects, tracks each one with a Kalman filter, and writes an annotated video, a CSV of every crossing, and a JSON summary.

Runs on a normal laptop CPU. No GPU, no model download, no API keys.

![demo](demo/demo.gif)

Full clip: `demo/demo.mp4`. Still frame: `demo/snapshot.png`.

## What you get

| File | Contents |
|---|---|
| `output/annotated.mp4` | Video with boxes, track IDs, trails, counting line, live counts |
| `output/crossings.csv` | One row per counted vehicle: frame, time in seconds, track ID, direction |
| `output/summary.json` | Totals per direction, frames processed, processing speed |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Try it on the built-in synthetic road scene (no video needed)
python -m trafficcount --out output

# 2. Run on your own video
python -m trafficcount --video my_road.mp4 --line-y 400 --out output
```

`--line-y` is the pixel row of the counting line. Default is the middle of the frame. Vehicles must move mostly up or down in the picture (camera looking along or across the road from above or at an angle). Horizontal traffic needs a small change to the crossing test in `pipeline.py`.

## How it works

1. **Detect** (`detect.py`): background subtraction (OpenCV MOG2), then morphology to clean the mask, then contours become boxes. Small blobs are dropped.
2. **Track** (`tracker.py`): every object gets a constant-velocity Kalman filter (state x, y, vx, vy). Detections are matched to predicted positions, nearest first, with a distance gate. Tracks survive a few missed frames and must be seen 3 times before they count.
3. **Count** (`pipeline.py`): a track is counted once, when its position passes from one side of the line to the other. Direction comes from the side it started on.

## Measured results, and what they do and do not show

The built-in scene is synthetic, so the true count is known exactly. This is the only data I measured on. I have not tested on real traffic footage in this repo.

```bash
python -m trafficcount.evaluate --seeds 1 2 3 4 5
```

Result on 5 random scenes of 600 frames each (`demo/evaluation.json`): 202 vehicles crossed the line, the counter reported 199, total absolute error 3 (98.5% count accuracy). The demo clip itself (seed 7, 900 frames) is a harder case: 62 counted vs 65 true (`demo/summary.json`). Speed was roughly 40 to 50 frames per second at 960x540 on the CPU of the machine it was built on.

Limits, stated plainly:
- Synthetic cars on a clean background are easier than real footage. Expect to tune `min_area`, the MOG2 threshold, and the counting line for a real camera.
- Background subtraction merges vehicles that overlap in the image, which causes missed counts in dense traffic. It also picks up anything that moves, such as people, shadows or swaying trees.
- Swapping the detector for a trained model (for example a YOLO model exported to ONNX) fixes most of this. `MotionDetector.detect(frame)` returns a list of `(x, y, w, h)` boxes, so any detector with the same output plugs in without touching the tracker or counter. That is paid-for work and is not included here.

## Tests

```bash
pip install pytest && pytest -q
```

## Project layout

```
trafficcount/   detect.py  tracker.py  pipeline.py  synth.py  evaluate.py  cli.py
tests/          basic tracker and counting tests
demo/           demo.mp4, demo.gif, snapshot.png, evaluation.json, summary.json, crossings.csv
```

## Author

Ahmed Adham, computer vision engineer (Giza, Egypt). Available for freelance work in video analytics, object detection and tracking, and real-time vision pipelines.
