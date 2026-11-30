"""Measure object-ID stability of the pipeline on a recorded clip.

    python tools/id_stability.py clips/table.mp4 --expect 3
    python tools/id_stability.py clips/table.mp4 --json out.json --sheet objects.png

Runs ONNX detector -> ByteTracker -> ObjectMemory over every frame, with time
taken from the video (frame index / fps), so results do not depend on how fast
this machine is. Reports:

  objects created     distinct object IDs shown (ideal: the number of physical
                      objects, --expect)
  ID changes          a new object ID shown where another object vanished shortly
                      before (within --change-gap s and --change-dist of the frame
                      diagonal): almost always the same physical object
                      re-identified. Fixed evaluator settings, independent of the
                      memory's own thresholds.
  ID switches on track  the object ID shown on one tracker track changes (the
                      same box on screen suddenly carries another ID), e.g. when
                      a label flip makes the memory start or pick another object
  label flips         the label shown for an object changes between consecutive
                      frames it is shown (what the viewer sees), and raw tracker
                      label changes per tracker ID (detector flicker)
  reconnections       an object ID moves to a new tracker ID

--sheet writes one crop per object (middle frame) to check what each ID was.
The repository whose modules are measured is the parent of this file's folder,
or --repo.
"""

import argparse
import collections
import contextlib
import inspect
import io
import json
import os
import sys
import time

import cv2
import numpy as np


def run(clip, repo, weights, memory_options):
    sys.path.insert(0, repo)
    from detector import OnnxDetector
    from memory import ObjectMemory
    from tracker import ByteTracker

    cap = cv2.VideoCapture(clip)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = OnnxDetector(os.path.join(repo, weights))
    tracker = ByteTracker()
    # Older revisions lack some options: pass only what this ObjectMemory accepts
    accepted = inspect.signature(ObjectMemory).parameters
    memory = ObjectMemory(**{k: v for k, v in memory_options.items() if k in accepted})
    if "appearance" in memory_options and "appearance" not in accepted:
        print("  note: this revision has no appearance switch", file=sys.stderr)
    tracker_takes_time = "now" in inspect.signature(tracker.update).parameters
    memory_takes_frame = "frame" in inspect.signature(memory.update).parameters

    frames = []  # per frame: {"tracks": [(tid, label, box)], "shown": {oid: (tid, label, box)}}
    log = io.StringIO()
    ms = dict.fromkeys(("decode", "detect", "track", "memory"), 0.0)
    i = 0
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        now = i / fps
        t1 = time.perf_counter()
        dets = detector.detect(frame)
        t2 = time.perf_counter()
        tracks = (tracker.update(dets, frame, now=now) if tracker_takes_time
                  else tracker.update(dets, frame))
        t3 = time.perf_counter()
        with contextlib.redirect_stdout(log):
            out = (memory.update(tracks, now, camera=0, frame=frame) if memory_takes_frame
                   else memory.update(tracks, now, camera=0))
        t4 = time.perf_counter()
        for k, a, b in (("decode", t0, t1), ("detect", t1, t2), ("track", t2, t3),
                        ("memory", t3, t4)):
            ms[k] += (b - a) * 1e3
        frames.append({
            "tracks": [(t.track_id, t.label, t.box) for t in tracks],
            "shown": {d["object_id"]: (d["track_id"], d["label"], d["box"]) for d in out},
        })
        shape = frame.shape
        i += 1
    if not frames:
        raise SystemExit(f"No frames in {clip}")
    timing = {k: round(v / len(frames), 2) for k, v in ms.items()}
    timing["fps"] = round(1e3 * len(frames) / sum(ms.values()), 2)
    return frames, fps, shape, log.getvalue(), timing


def analyse(frames, fps, shape, log, expect, change_gap, change_dist):
    diag = float(np.hypot(shape[0], shape[1]))
    n = len(frames)
    objects = collections.OrderedDict()  # oid -> stats
    for i, fr in enumerate(frames):
        for oid, (tid, label, box) in fr["shown"].items():
            o = objects.setdefault(oid, {
                "first": i, "last": i, "frames": 0, "tracker_ids": [], "labels": [],
                "label_flips": 0, "first_pos": None, "last_pos": None, "reconnections": 0,
            })
            pos = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            if o["frames"] and label != o["labels"][-1]:
                o["label_flips"] += 1
            if o["tracker_ids"] and tid != o["tracker_ids"][-1]:
                o["reconnections"] += 1
            if not o["tracker_ids"] or o["tracker_ids"][-1] != tid:
                o["tracker_ids"].append(tid)
            o["labels"].append(label)
            o["first_pos"] = o["first_pos"] or pos
            o["last_pos"], o["last"] = pos, i
            o["frames"] += 1

    # ID changes: a new ID born near where an earlier ID was last seen, shortly after
    changes = []
    successor = {}
    for oid, o in objects.items():
        best = None
        for pid, p in objects.items():
            if pid == oid or p["last"] >= o["first"] or pid in successor.values():
                continue
            gap = (o["first"] - p["last"]) / fps
            dist = float(np.hypot(o["first_pos"][0] - p["last_pos"][0],
                                  o["first_pos"][1] - p["last_pos"][1])) / diag
            if gap <= change_gap and dist <= change_dist and (best is None or gap < best[1]):
                best = (pid, gap, dist)
        if best:
            pid, gap, dist = best
            successor[pid] = oid
            changes.append({"old": pid, "new": oid, "frame": o["first"],
                            "gap_s": round(gap, 2), "dist": round(dist, 3)})

    # chains of IDs that were one physical object (by the rule above)
    root = {}
    for c in changes:
        root[c["new"]] = root.get(c["old"], c["old"])
    chains = collections.defaultdict(list)
    for oid in objects:
        chains[root.get(oid, oid)].append(oid)

    # ID shown on the same tracker track changes between frames where it is shown
    track_switches = 0
    last_shown = {}
    for fr in frames:
        for oid, (tid, _, _) in fr["shown"].items():
            if tid in last_shown and last_shown[tid] != oid:
                track_switches += 1
            last_shown[tid] = oid

    raw_flips = 0
    last_label = {}
    for fr in frames:
        for tid, label, _ in fr["tracks"]:
            if tid in last_label and last_label[tid] != label:
                raw_flips += 1
            last_label[tid] = label

    track_frames = sum(len(fr["tracks"]) for fr in frames)
    shown_frames = sum(len(fr["shown"]) for fr in frames)
    per_object = {
        str(oid): {
            "label": collections.Counter(o["labels"]).most_common(1)[0][0],
            "frames": [o["first"], o["last"]], "shown_frames": o["frames"],
            "tracker_ids": len(set(o["tracker_ids"])), "reconnections": o["reconnections"],
            "label_flips": o["label_flips"],
            "labels": dict(collections.Counter(o["labels"])),
        } for oid, o in objects.items()
    }
    return {
        "frames": n, "fps": round(fps, 2), "seconds": round(n / fps, 1),
        "objects_created": len(objects),
        "expected_objects": expect,
        "excess_ids": (len(objects) - expect) if expect else None,
        "id_changes": len(changes),
        "id_switches_on_track": track_switches,
        "id_change_events": changes,
        "id_chains": {str(k): v for k, v in chains.items()},
        "label_flips_shown": sum(o["label_flips"] for o in objects.values()),
        "label_flips_tracker": raw_flips,
        "reconnections": sum(o["reconnections"] for o in objects.values()),
        "reconnected_log_lines": sum(l.startswith("RECONNECTED") for l in log.splitlines()),
        "tracker_ids": len({tid for fr in frames for tid, _, _ in fr["tracks"]}),
        "track_frames": track_frames, "track_frames_not_shown": track_frames - shown_frames,
        "objects": per_object,
    }


def contact_sheet(clip, frames, path, size=(110, 110)):
    by_oid = collections.defaultdict(list)
    for i, fr in enumerate(frames):
        for oid in fr["shown"]:
            by_oid[oid].append(i)
    need = {idx[len(idx) // 2] for idx in by_oid.values()}
    images, cap = {}, cv2.VideoCapture(clip)
    for i in range(max(need, default=-1) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if i in need:
            images[i] = frame
    tiles = []
    for oid, idx in by_oid.items():
        i = idx[len(idx) // 2]
        _, label, (x1, y1, x2, y2) = frames[i]["shown"][oid]
        crop = images[i][y1:y2, x1:x2]
        tile = np.full((size[1] + 34, size[0], 3), 255, np.uint8)
        if crop.size:
            s = min(size[0] / crop.shape[1], size[1] / crop.shape[0])
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
            tile[34:34 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(tile, f"#{oid} {label[:12]}", (2, 13), 0, 0.38, (0, 0, 0), 1)
        cv2.putText(tile, f"f{idx[0]}-{idx[-1]}", (2, 28), 0, 0.36, (90, 90, 90), 1)
        tiles.append(tile)
    if not tiles:
        return
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clip")
    parser.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="repository whose detector/tracker/memory are measured")
    parser.add_argument("--weights", default="yolov8n.onnx")
    parser.add_argument("--expect", type=int, default=0, help="number of physical objects")
    parser.add_argument("--change-gap", type=float, default=10.0,
                        help="ID change: new ID within this many seconds after the old one vanished")
    parser.add_argument("--change-dist", type=float, default=0.2,
                        help="ID change: ... and within this fraction of the frame diagonal")
    parser.add_argument("--appearance", action="store_true",
                        help="ObjectMemory(appearance=True): colour-histogram matching")
    parser.add_argument("--max-gap", type=float, default=None,
                        help="ObjectMemory max_gap in seconds (default: the revision's own)")
    parser.add_argument("--json", help="write the full report here")
    parser.add_argument("--sheet", help="write a contact sheet (one crop per object ID) here")
    args = parser.parse_args()

    options = {}
    if args.appearance:
        options["appearance"] = True
    if args.max_gap is not None:
        options["max_gap"] = args.max_gap
    frames, fps, shape, log, timing = run(args.clip, os.path.abspath(args.repo), args.weights,
                                          options)
    r = analyse(frames, fps, shape, log, args.expect, args.change_gap, args.change_dist)
    r["timing_ms"] = timing
    r["options"] = options

    print(f"{args.clip}: {r['frames']} frames, {r['seconds']} s at {r['fps']} fps "
          f"({os.path.abspath(args.repo)})")
    print(f"  objects created      {r['objects_created']}"
          + (f"  (expected {args.expect}, excess {r['excess_ids']})" if args.expect else ""))
    print(f"  ID changes           {r['id_changes']}")
    print(f"  ID switches on track {r['id_switches_on_track']}")
    print(f"  label flips shown    {r['label_flips_shown']}  (tracker-level: {r['label_flips_tracker']})")
    print(f"  reconnections        {r['reconnections']}")
    print(f"  pipeline FPS         {timing['fps']}  (ms/frame: decode {timing['decode']}, "
          f"detect {timing['detect']}, track {timing['track']}, memory {timing['memory']})")
    print(f"  tracker IDs          {r['tracker_ids']}  "
          f"(track-frames not shown: {r['track_frames_not_shown']}/{r['track_frames']})")
    print("  per object:")
    for oid, o in r["objects"].items():
        labels = ", ".join(f"{k} {v}" for k, v in sorted(o["labels"].items(), key=lambda kv: -kv[1]))
        print(f"    #{oid:>3s} {o['label']:12s} frames {o['frames'][0]:4d}-{o['frames'][1]:4d}"
              f"  tracker IDs {o['tracker_ids']:2d}  reconn {o['reconnections']:2d}"
              f"  flips {o['label_flips']:2d}  [{labels}]")
    print("  ID chains (IDs judged to be one physical object):")
    for root, chain in r["id_chains"].items():
        if len(chain) > 1:
            print(f"    {' -> '.join('#' + str(c) for c in chain)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1)
    if args.sheet:
        contact_sheet(args.clip, frames, args.sheet)


if __name__ == "__main__":
    main()
