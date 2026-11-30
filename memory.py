"""Persistent object memory: stable IDs on top of short-lived tracker IDs.

ByteTrack IDs change when an object is lost for too long or re-detected. We
keep our own object records and reconnect a new tracker ID to a recently lost
object of a compatible label (within MAX_GAP seconds and MAX_DISTANCE).

Labels: the detector's class flickers (a phone is sometimes a "remote", a
white mouse often a "toilet"). Each object keeps its last LABEL_HISTORY labels
and shows the majority. A tracker track keeps its object whatever label the
detector gives it: ByteTrack's continuity is the evidence of identity, the
label is only voted on. A new track can reconnect to a lost object if its
label, or one in the same CONFUSION_GROUPS entry, is among the object's
recent labels.

Reconnection is a global assignment, not greedy nearest-position matching:
every unmatched track is compared with every recently lost object of a
compatible label, using

    cost = distance / max distance + APPEARANCE_WEIGHT * bhattacharyya(hists)

where each object keeps a running-average H-S colour histogram of its box
crop. The cost matrix is solved with lap (Hungarian / Jonker-Volgenant) and
pairs costing more than MAX_COST stay unmatched. So two objects of the same
class that swap places get their own IDs back when their colours differ.

Appearance is optional and OFF by default (ObjectMemory(appearance=True),
main.py --appearance): then no histograms are computed and the cost is the
normalized distance alone. Stable IDs are the goal; telling identical objects
apart is a bonus. MAX_GAP is long (120 s) so an object hidden for a while and
put back near the same place keeps its ID.

MAX_DISTANCE is a fraction of the frame diagonal, so the same setting works
at 640x480 and 1920x1080.

A track that matches no lost object becomes a NEW object only after it has
been seen for CONFIRM_FRAMES consecutive frames with compatible labels; until
then it is pending and not returned, so one-frame misclassifications do not
turn into objects. A pending track can still reconnect to a lost object.

Several cameras can share one memory (one object-ID space). Each camera has its
own tracker, so tracker IDs, visibility and reconnection are kept per camera:
pixel positions from different cameras are not comparable.
"""

from collections import Counter, deque

import cv2
import lap
import numpy as np

MAX_DISTANCE = 0.15       # Fraction of the frame diagonal; farther pairs never reconnect
DEFAULT_FRAME_SIZE = (640, 480)  # Used for the diagonal when update() gets no frame
MAX_GAP = 120             # Seconds an object may be lost and still reconnect
APPEARANCE_WEIGHT = 1.0   # Weight of the Bhattacharyya distance (0..1) in the cost
MAX_COST = 1.0            # Reconnection pairs costing more than this are rejected
CONFIRM_FRAMES = 5        # Consecutive frames before an unmatched track is a new object
LABEL_HISTORY = 15        # Labels kept per object for the majority vote
CONFUSION_GROUPS = (      # COCO classes the detector mixes up for one physical object
    ("cell phone", "remote"),
    ("cup", "wine glass", "bottle", "vase"),
)
HIST_ALPHA = 0.1          # Running-average weight of the newest histogram
HIST_BINS = (16, 16)      # Hue, saturation bins
_NO_MATCH = 1e6           # Cost of forbidden pairs (above any cost_limit)


def color_histogram(frame, box):
    """Normalized (sum 1) H-S histogram of the box crop, or None if the crop is empty."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, int(x1)), min(w, int(x2))
    y1, y2 = max(0, int(y1)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    total = hist.sum()
    return hist / total if total > 0 else None


def bhattacharyya(h1, h2):
    """Bhattacharyya distance of two normalized histograms: 0 identical, 1 disjoint."""
    bc = float(np.sum(np.sqrt(h1 * h2)))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def blend(old, new, alpha=HIST_ALPHA):
    if old is None:
        return new
    if new is None:
        return old
    return (1.0 - alpha) * old + alpha * new


def majority(labels):
    """Most frequent label; ties go to the most recent of the tied labels."""
    counts = Counter(labels)
    top = max(counts.values())
    return next(label for label in reversed(labels) if counts[label] == top)


class ObjectMemory:
    def __init__(self, max_distance=MAX_DISTANCE, max_gap=MAX_GAP,
                 appearance_weight=APPEARANCE_WEIGHT, max_cost=MAX_COST,
                 confirm_frames=CONFIRM_FRAMES, hist_alpha=HIST_ALPHA,
                 label_history=LABEL_HISTORY, confusion_groups=CONFUSION_GROUPS,
                 frame_size=DEFAULT_FRAME_SIZE, appearance=False):
        self.max_distance = max_distance  # fraction of the frame diagonal
        self.max_gap = max_gap
        self.appearance = appearance  # colour-histogram matching on/off
        self.appearance_weight = appearance_weight
        self.max_cost = max_cost
        self.confirm_frames = confirm_frames
        self.hist_alpha = hist_alpha
        self.label_history = label_history
        self._group = {label: min(g) for g in confusion_groups for label in g}
        self.default_diagonal = float(np.hypot(*frame_size))
        # object_id -> {label, labels, position, last_seen, visible, camera, hist}
        self.objects = {}
        self.tracker_to_object = {}  # (camera, tracker id) -> object_id
        self.pending = {}            # (camera, tracker id) -> {group, labels, frames, hist}
        self.next_object_id = 1

    def group(self, label):
        """Confusion-group key of a label (the label itself if it has no group)."""
        return self._group.get(label, label)

    def compatible(self, a, b):
        return self.group(a) == self.group(b)

    def label_fits(self, label, obj):
        """Can a track labelled `label` be this object? (any recent label, by group)"""
        g = self.group(label)
        return any(self.group(seen) == g for seen in obj["labels"]) or \
            self.group(obj["label"]) == g

    def update(self, tracks, now, camera=0, frame=None):
        """Assign a stable object ID to every confirmed track from `camera`.

        `frame` is the BGR image the tracks come from; it sets the frame
        diagonal for MAX_DISTANCE (DEFAULT_FRAME_SIZE without it) and, with
        appearance on, feeds the colour histograms.

        Returns a list of dicts: track_id, label (the object's majority
        label), box, position, object_id, camera. Pending tracks (not yet
        confirmed as new objects) are left out.
        """
        diagonal = (float(np.hypot(*frame.shape[:2])) if frame is not None
                    else self.default_diagonal)
        max_px = self.max_distance * diagonal

        # Mark this camera's objects missing until observed again
        for obj in self.objects.values():
            if obj["camera"] == camera:
                obj["visible"] = False

        detections = []
        for t in tracks:
            x1, y1, x2, y2 = t.box
            detections.append({
                "track_id": t.track_id,
                "label": t.label,
                "box": t.box,
                "position": ((x1 + x2) // 2, (y1 + y2) // 2),
                "camera": camera,
                "hist": color_histogram(frame, t.box) if self.appearance else None,
            })

        # First, preserve existing tracker mappings, whatever the label (it is voted on)
        used_ids = set()
        unmatched = []

        for det in detections:
            tid = (camera, det["track_id"])
            obj_id = self.tracker_to_object.get(tid)

            if obj_id in self.objects and obj_id not in used_ids:
                det["object_id"] = obj_id
                used_ids.add(obj_id)
            else:
                self.tracker_to_object.pop(tid, None)
                unmatched.append(det)

        # Pending bookkeeping: count consecutive frames with compatible labels
        seen = set()
        for det in unmatched:
            tid = (camera, det["track_id"])
            seen.add(tid)
            p = self.pending.get(tid)
            if p is None or p["group"] != self.group(det["label"]):
                p = self.pending[tid] = {"group": self.group(det["label"]), "labels": [],
                                         "frames": 0, "hist": None}
            p["frames"] += 1
            p["labels"].append(det["label"])
            p["hist"] = blend(p["hist"], det["hist"], self.hist_alpha)
        for tid in [k for k in self.pending if k[0] == camera and k not in seen]:
            del self.pending[tid]  # missed a frame (or got mapped): start over

        # Reconnect unmatched tracks to recently lost objects (global assignment)
        lost = [obj_id for obj_id, obj in self.objects.items()
                if obj_id not in used_ids and obj["camera"] == camera
                and now - obj["last_seen"] <= self.max_gap]
        matches = self._match(unmatched, lost, max_px)

        for i, det in enumerate(unmatched):
            tid = (camera, det["track_id"])
            if i in matches:
                obj_id = matches[i]
                # Retire previous tracker mapping
                for old_tid, old_id in list(self.tracker_to_object.items()):
                    if old_id == obj_id:
                        del self.tracker_to_object[old_tid]
                print(f"RECONNECTED: object #{obj_id}")
            elif self.pending[tid]["frames"] >= self.confirm_frames:
                obj_id = self.next_object_id
                self.next_object_id += 1
                self.objects[obj_id] = {
                    "label": det["label"], "camera": camera,
                    "labels": deque(self.pending[tid]["labels"][:-1], maxlen=self.label_history),
                    "hist": self.pending[tid]["hist"],
                }
                print(f"NEW OBJECT: #{obj_id}")
            else:
                continue  # still pending

            p = self.pending.pop(tid)
            if i in matches:
                # Fold in what the track looked like while it was pending
                det["hist"] = p["hist"]
                self.objects[obj_id]["labels"].extend(p["labels"][:-1])
            else:
                det["hist"] = None  # already the object's histogram
            self.tracker_to_object[tid] = obj_id
            det["object_id"] = obj_id
            used_ids.add(obj_id)

        # Update memory
        confirmed = [det for det in detections if "object_id" in det]
        for det in confirmed:
            obj = self.objects[det["object_id"]]
            obj["labels"].append(det["label"])
            obj.update({
                "label": majority(obj["labels"]),
                "position": det["position"],
                "last_seen": now,
                "visible": True,
                "camera": camera,
                "hist": blend(obj.get("hist"), det.pop("hist"), self.hist_alpha),
            })
            det["label"] = obj["label"]
        for det in detections:
            det.pop("hist", None)

        return confirmed

    def _match(self, dets, lost, max_px):
        """Hungarian matching of unmatched detections to lost object IDs.

        Returns {detection index: object_id} for pairs within max_cost.
        """
        if not dets or not lost:
            return {}

        cost = np.full((len(dets), len(lost)), _NO_MATCH)
        for i, det in enumerate(dets):
            for j, obj_id in enumerate(lost):
                obj = self.objects[obj_id]
                if not self.label_fits(det["label"], obj):
                    continue
                dist = np.hypot(det["position"][0] - obj["position"][0],
                                det["position"][1] - obj["position"][1])
                if dist > max_px:
                    continue
                c = dist / max_px
                hist = self.pending.get((det["camera"], det["track_id"]), {}).get("hist")
                if hist is not None and obj.get("hist") is not None:
                    c += self.appearance_weight * bhattacharyya(hist, obj["hist"])
                if c <= self.max_cost:
                    cost[i, j] = c

        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=self.max_cost)
        return {i: lost[j] for i, j in enumerate(x) if j >= 0}
