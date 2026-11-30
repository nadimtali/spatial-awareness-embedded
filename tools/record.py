"""Record a test clip from a camera into clips/, following a timed script.

    python tools/record.py                      # 60 s from camera 0 -> clips/clip_<time>.mp4
    python tools/record.py --out clips/table.mp4

Prints the script, waits for Enter, counts down, then records. The current
step is printed in the terminal and shown on the preview when it changes.
The script is saved next to the clip (<clip>.script.json) for analysis.
Run it in a terminal (it reads Enter from stdin).

Frames are written as they arrive and the file's frame rate is the measured
one, so playback (and frame-index time in tools/id_stability.py) matches real
time even when the camera delivers fewer frames than it advertises.
"""

import argparse
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera import configure_webcam  # noqa: E402

# (start s, end s, what to do): the ID-stability test scene
SCRIPT = [
    (0, 10, "Two phones + cup visible, untouched"),
    (10, 30, "Hide phone A under a laptop (20 s)"),
    (30, 35, "Put phone A back in the same place"),
    (35, 40, "Cover phone B with your hand (~3 s)"),
    (40, 60, "All visible, untouched"),
]


def step_at(t):
    for start, end, text in SCRIPT:
        if start <= t < end:
            return text
    return SCRIPT[-1][2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", default=None, help="default clips/clip_<YYYYmmdd_HHMMSS>.mp4")
    parser.add_argument("--countdown", type=float, default=3.0,
                        help="seconds of preview before recording starts")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    out = args.out or os.path.join("clips", time.strftime("clip_%Y%m%d_%H%M%S.mp4"))
    if os.path.splitext(out)[1].lower() != ".mp4":
        raise SystemExit(f"--out must end in .mp4 (got {out!r})")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; pick another --out or move it away")
    # Fail now, not after 60 s of recording into nothing
    probe = cv2.VideoWriter(out, fourcc, 30.0, (640, 480))
    ok = probe.isOpened()
    probe.release()
    if os.path.exists(out):
        os.remove(out)
    if not ok:
        raise SystemExit(f"Cannot write video to {out}")

    print(f"Recording {args.seconds:.0f} s to {out}. Script:")
    for start, end, text in SCRIPT:
        if start < args.seconds:
            print(f"  {start:3d}-{min(end, args.seconds):3.0f} s  {text}")
    input("Set up the scene, then press Enter to start (countdown follows)... ")

    # Open after Enter, so no frames from the wait sit in the driver's buffer
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    cam_fourcc, w, h, cam_fps = configure_webcam(cap)  # same MJPEG 640x480 @ 30 as main.py
    print(f"camera {args.camera}: {cam_fourcc} {w}x{h} @ {cam_fps:g} fps")
    show = not args.no_preview

    def preview(frame, text, step=""):
        if not show:
            return True
        view = frame.copy()
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(view, step, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("record", view)
        return cv2.waitKey(1) & 0xFF != ord("q")

    # Countdown (not recorded) so you can get into position; also measures fps
    t0 = time.monotonic()
    t_end = t0 + args.countdown
    n = 0
    while time.monotonic() < t_end:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Camera stopped delivering frames")
        n += 1
        if not preview(frame, f"starting in {t_end - time.monotonic():.0f} s", step_at(0)):
            return
    fps_guess = n / max(time.monotonic() - t0, 1e-6) if n > 1 else 30.0

    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(out, fourcc, fps_guess, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot write video to {out}")
    count = 0
    current = None
    start = time.monotonic()
    while (elapsed := time.monotonic() - start) < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        count += 1
        step = step_at(elapsed)
        if step != current:
            print(f"  [{elapsed:4.1f} s] {step}", flush=True)
            current = step
        if not preview(frame, f"REC {elapsed:4.1f} / {args.seconds:.0f} s", step):
            break
    duration = time.monotonic() - start
    writer.release()
    cap.release()
    if show:
        cv2.destroyAllWindows()
    if not count:
        raise SystemExit("No frames recorded")

    fps = count / duration
    if abs(fps - fps_guess) / fps > 0.02:
        # Rewrite with the real rate so frame index / fps is wall-clock time
        tmp = out + ".tmp.mp4"
        os.replace(out, tmp)
        src = cv2.VideoCapture(tmp)
        writer = cv2.VideoWriter(out, fourcc, fps, (w, h))
        if not writer.isOpened():
            os.replace(tmp, out)  # keep the recording, with the estimated rate
            raise SystemExit(f"Could not rewrite {out} at {fps:.2f} fps; kept it at "
                             f"{fps_guess:.2f} fps")
        while True:
            ok, frame = src.read()
            if not ok:
                break
            writer.write(frame)
        writer.release()
        src.release()
        os.remove(tmp)
    written = int(cv2.VideoCapture(out).get(cv2.CAP_PROP_FRAME_COUNT))
    if written != count:
        print(f"WARNING: {out} has {written} frames, {count} were captured")
    with open(out + ".script.json", "w") as f:
        json.dump({"seconds": round(duration, 2), "fps": round(fps, 3),
                   "script": [list(s) for s in SCRIPT]}, f, indent=1)
    print(f"{out}: {count} frames, {w}x{h}, {duration:.1f} s, {fps:.2f} fps")


if __name__ == "__main__":
    main()
