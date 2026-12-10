import argparse
import json
import os
import cv2
from . import synth
from .pipeline import run


def video_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def gen():
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f
    return gen(), fps, h


def main(argv=None):
    p = argparse.ArgumentParser(prog="trafficcount",
                                description="Count vehicles crossing a line in a video. CPU only.")
    p.add_argument("--video", help="input video file. Omit to use the built-in synthetic scene.")
    p.add_argument("--line-y", type=int, help="y pixel of the counting line (default: middle of frame)")
    p.add_argument("--frames", type=int, default=900, help="synthetic scene length")
    p.add_argument("--seed", type=int, default=7, help="synthetic scene seed")
    p.add_argument("--out", default="output", help="output folder")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.video:
        frames, fps, h = video_frames(a.video)
        line_y = a.line_y or h // 2
    else:
        frames, fps, line_y = synth.generate(a.frames, a.seed), 25, a.line_y or synth.H // 2
    s = run(frames, line_y, out_video=f"{a.out}/annotated.mp4", out_csv=f"{a.out}/crossings.csv",
            out_json=f"{a.out}/summary.json", fps=fps,
            snapshot_path=f"{a.out}/snapshot.png", snapshot_frame=400)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
