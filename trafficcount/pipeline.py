"""Detect -> track -> count line crossings -> annotate."""
import csv
import json
import time
import cv2
from .detect import MotionDetector
from .tracker import Tracker, Track

GREEN, RED, WHITE = (60, 200, 60), (50, 50, 230), (255, 255, 255)


def run(frames, line_y, out_video=None, out_csv=None, out_json=None, fps=25,
        snapshot_path=None, snapshot_frame=None, warmup=30):
    """frames: iterable of BGR images, or (image, truth) tuples.
    Returns summary dict. Counts only after `warmup` frames so the background model settles."""
    Track._next_id = 1
    det, trk = MotionDetector(), Tracker()
    counts = {"down": 0, "up": 0}
    events, writer, n, t0 = [], None, 0, time.time()
    truth = None
    for item in frames:
        frame, truth = item if isinstance(item, tuple) else (item, None)
        h, w = frame.shape[:2]
        boxes = det.detect(frame)
        active = trk.step(boxes)
        for t in active:
            x, y = t.pos
            if n > warmup and not t.counted:
                if t.prev_y < line_y <= y:
                    d = "down"
                elif t.prev_y > line_y >= y:
                    d = "up"
                else:
                    d = None
                if d:
                    t.counted = True
                    counts[d] += 1
                    events.append({"frame": n, "time_s": round(n / fps, 2), "track_id": t.id, "direction": d})
            t.prev_y = y
        vis = frame.copy()
        cv2.line(vis, (0, line_y), (w, line_y), RED, 2)
        for t in active:
            x, y, bw, bh = t.box
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), GREEN, 2)
            cv2.putText(vis, f"#{t.id}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
            pts = [(int(a), int(b)) for a, b in t.trail]
            for p, q in zip(pts, pts[1:]):
                cv2.line(vis, p, q, (0, 220, 255), 2)
        cv2.rectangle(vis, (0, 0), (250, 70), (0, 0, 0), -1)
        cv2.putText(vis, f"Down: {counts['down']}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
        cv2.putText(vis, f"Up:   {counts['up']}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
        if out_video:
            if writer is None:
                writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
        if snapshot_path and n == snapshot_frame:
            cv2.imwrite(snapshot_path, vis)
        n += 1
    if writer:
        writer.release()
    secs = time.time() - t0
    summary = {"frames": n, "counts": counts, "processing_fps": round(n / secs, 1) if secs else None}
    if truth is not None:
        summary["ground_truth"] = truth
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["frame", "time_s", "track_id", "direction"])
            wr.writeheader()
            wr.writerows(events)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
    return summary
