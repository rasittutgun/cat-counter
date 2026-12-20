#!/usr/bin/env python3
"""
Cat Counter
===========
Every PERIOD seconds: grab one picture from the camera, ask an AI model
"where are the cats?", count them, write the result to a CSV file and
(optionally) save the picture with boxes drawn around each cat.

Examples
--------
  # Normal use: go2rtc is running on this Pi and serves the Mi camera as "cat_cam"
  python3 cat_counter.py --period 60

  # Quick test with a photo or a folder of photos (no camera needed)
  python3 cat_counter.py --source test_photos/ --once

  # Test with a recorded video, one measurement every 5 s of video time
  python3 cat_counter.py --source my_cats.mp4 --period 5

  # Count something else (any of the 80 COCO classes: dog, person, bird ...)
  python3 cat_counter.py --target dog
"""

import argparse
import csv
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_TYPES = {".mp4", ".avi", ".mkv", ".mov"}


# ---------------------------------------------------------------------------
# 1) Settings from the command line
# ---------------------------------------------------------------------------
def get_settings():
    p = argparse.ArgumentParser(description="Count cats in a camera picture every N seconds.")
    p.add_argument("--source", default="http://127.0.0.1:1984/api/frame.jpeg?src=cat_cam",
                   help="where pictures come from: go2rtc snapshot URL, rtsp:// URL, "
                        "webcam number (0), a video file, an image file or a folder of images")
    p.add_argument("--period", type=float, default=60, help="seconds between two counts")
    p.add_argument("--model", default="yolo26n.pt",
                   help="YOLO model: yolo26n.pt, or the faster yolo26n_ncnn_model folder on a Pi")
    p.add_argument("--target", default="cat", help="what to count (a COCO class name)")
    p.add_argument("--conf", type=float, default=0.40,
                   help="minimum confidence 0..1; higher = fewer false cats, more missed cats")
    p.add_argument("--imgsz", type=int, default=640, help="image size given to the model")
    p.add_argument("--log", default="cat_log.csv", help="CSV file for the results")
    p.add_argument("--snapshots", default="snapshots", help="folder for annotated pictures")
    p.add_argument("--save", choices=["cats", "all", "none"], default="cats",
                   help="which pictures to save: only when cats are seen, all, or none")
    p.add_argument("--once", action="store_true", help="do one count and stop")
    p.add_argument("--show", action="store_true", help="show the picture in a window (needs a screen)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 2) Picture sources: each one has a .read() that returns the newest picture
# ---------------------------------------------------------------------------
class SnapshotURL:
    """Asks an HTTP address for one JPEG picture each time (go2rtc /api/frame.jpeg)."""
    def __init__(self, url):
        self.url = url

    def read(self):
        try:
            with urllib.request.urlopen(self.url, timeout=15) as reply:
                data = np.frombuffer(reply.read(), dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as err:
            print(f"  could not get a picture: {err}")
            return None


class LiveStream:
    """RTSP stream or webcam. A helper thread reads frames non-stop and keeps
    only the newest one, so we never get an old picture stuck in a buffer."""
    def __init__(self, address):
        self.address = int(address) if address.isdigit() else address
        self.latest = None
        self.lock = threading.Lock()
        threading.Thread(target=self._keep_reading, daemon=True).start()

    def _keep_reading(self):
        while True:
            cap = cv2.VideoCapture(self.address)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.latest = frame
            cap.release()
            print("  stream lost, reconnecting in 5 s ...")
            time.sleep(5)

    def read(self):
        for _ in range(100):               # wait up to 10 s for the first frame
            with self.lock:
                if self.latest is not None:
                    return self.latest.copy()
            time.sleep(0.1)
        return None


class VideoFile:
    """Recorded video: each read() jumps PERIOD seconds forward in the video,
    so a one-hour recording can be tested in a minute."""
    def __init__(self, path, period):
        self.cap = cv2.VideoCapture(str(path))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.step = max(1, round(period * fps))
        self.index = 0

    def read(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index)
        ok, frame = self.cap.read()
        self.index += self.step
        return frame if ok else None


class ImageFiles:
    """One image or a folder of images, used one after another."""
    def __init__(self, path):
        path = Path(path)
        self.files = sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_TYPES) \
            if path.is_dir() else [path]
        self.index = 0

    def read(self):
        if self.index >= len(self.files):
            return None
        frame = cv2.imread(str(self.files[self.index]))
        self.index += 1
        return frame


def open_source(source, period):
    if source.startswith(("http://", "https://")):
        return SnapshotURL(source), True
    if source.startswith("rtsp://") or source.isdigit():
        return LiveStream(source), True
    suffix = Path(source).suffix.lower()
    if suffix in VIDEO_TYPES:
        return VideoFile(source, period), False
    return ImageFiles(source), False      # files: no waiting between counts


# ---------------------------------------------------------------------------
# 3) The AI part: find and count the target objects in one picture
# ---------------------------------------------------------------------------
def count_objects(model, frame, class_id, conf, imgsz):
    result = model.predict(frame, classes=[class_id], conf=conf, imgsz=imgsz, verbose=False)[0]
    scores = [round(float(s), 2) for s in result.boxes.conf]
    return len(scores), scores, result.plot()     # plot() = picture with boxes drawn


# ---------------------------------------------------------------------------
# 4) Main loop
# ---------------------------------------------------------------------------
def main():
    s = get_settings()

    print(f"Loading model {s.model} ...")
    model = YOLO(s.model, task="detect")
    names = {name: idx for idx, name in model.names.items()}
    if s.target not in names:
        raise SystemExit(f"'{s.target}' is not a class of this model. Choose from: {sorted(names)}")
    class_id = names[s.target]

    camera, live = open_source(s.source, s.period)

    log_path = Path(s.log)
    new_file = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_file:
        writer.writerow(["time", "target", "count", "confidences", "snapshot"])
    Path(s.snapshots).mkdir(exist_ok=True)

    print(f"Counting '{s.target}' every {s.period:g} s from {s.source}  (Ctrl+C to stop)")
    try:
        while True:
            start = time.time()
            frame = camera.read()
            if frame is None:
                if not live:
                    print("No more pictures, finished.")
                    break
            else:
                now = datetime.now()
                n, scores, drawn = count_objects(model, frame, class_id, s.conf, s.imgsz)

                snap = ""
                if s.save == "all" or (s.save == "cats" and n > 0):
                    snap = str(Path(s.snapshots) / f"{now:%Y%m%d_%H%M%S}_{n}{s.target}.jpg")
                    cv2.imwrite(snap, drawn)

                writer.writerow([now.isoformat(timespec="seconds"), s.target, n, " ".join(map(str, scores)), snap])
                log.flush()
                print(f"{now:%H:%M:%S}  {s.target}s: {n}  {scores if scores else ''}")

                if s.show:
                    cv2.imshow("Cat Counter", drawn)
                    cv2.waitKey(1)

            if s.once:
                break
            if live:                                    # wait until the next period starts
                time.sleep(max(0.0, s.period - (time.time() - start)))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        log.close()


if __name__ == "__main__":
    main()
