"""Unit tests for ObjectMemory and the ByteTrack lost-track buffer.

Run: python -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detector import Detections  # noqa: E402
from memory import (CONFIRM_FRAMES, ObjectMemory, bhattacharyya,  # noqa: E402
                    color_histogram, majority)
from tracker import ByteTracker, Track  # noqa: E402

RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)  # BGR
H, W = 300, 600
DIAG = float(np.hypot(W, H))
MAX_130PX = 130 / DIAG  # a 130 px reconnection radius in the test frame


def track(tid, cx, label="person", cy=150, half=20):
    return Track(track_id=tid, box=(cx - half, cy - half, cx + half, cy + half),
                 class_id=0, label=label, score=0.9)


def render(objs, size=(W, H)):
    """Grey frame with each (track, colour) box painted in its colour."""
    frame = np.full((size[1], size[0], 3), 128, np.uint8)
    for t, color in objs:
        x1, y1, x2, y2 = t.box
        frame[y1:y2, x1:x2] = color
    return frame


class Clock:
    """Feeds frames to a memory at 10 fps, silencing its prints."""

    def __init__(self, memory, size=(W, H)):
        self.memory, self.now, self.size = memory, 0.0, size

    def _update(self, objs, camera, use_frame, dt):
        self.now += dt
        frame = render(objs, self.size) if use_frame else None
        with contextlib.redirect_stdout(io.StringIO()):
            return self.memory.update([t for t, _ in objs], self.now, camera=camera, frame=frame)

    def step(self, objs, camera=0, use_frame=True, dt=0.1):
        """track_id -> object_id for the tracks the memory returns."""
        out = self._update(objs, camera, use_frame, dt)
        return {d["track_id"]: d["object_id"] for d in out}

    def labels(self, objs, camera=0, use_frame=True, dt=0.1):
        """track_id -> (object_id, shown label)."""
        out = self._update(objs, camera, use_frame, dt)
        return {d["track_id"]: (d["object_id"], d["label"]) for d in out}

    def confirm(self, objs, **kw):
        for _ in range(CONFIRM_FRAMES):
            ids = self.step(objs, **kw)
        return ids


class TestAppearance(unittest.TestCase):
    def test_histogram_and_distance(self):
        t = track(1, 100)
        red = color_histogram(render([(t, RED)]), t.box)
        blue = color_histogram(render([(t, BLUE)]), t.box)
        self.assertAlmostEqual(float(red.sum()), 1.0, places=5)
        self.assertAlmostEqual(bhattacharyya(red, red), 0.0, places=3)
        self.assertGreater(bhattacharyya(red, blue), 0.99)

    def test_empty_or_missing_crop(self):
        frame = render([])
        self.assertIsNone(color_histogram(frame, (W + 10, 0, W + 50, 40)))
        self.assertIsNone(color_histogram(frame, (50, 50, 50, 90)))
        self.assertIsNone(color_histogram(None, (0, 0, 10, 10)))

    def test_running_average(self):
        mem = ObjectMemory(hist_alpha=0.5, appearance=True)
        clk = Clock(mem)
        a = track(1, 100)
        oid = clk.confirm([(a, RED)])[1]
        red = mem.objects[oid]["hist"].copy()
        clk.step([(a, BLUE)])
        blue = color_histogram(render([(a, BLUE)]), a.box)
        np.testing.assert_allclose(mem.objects[oid]["hist"], 0.5 * red + 0.5 * blue, atol=1e-6)


class TestConfirmation(unittest.TestCase):
    def setUp(self):
        self.mem = ObjectMemory()
        self.clk = Clock(self.mem)

    def test_new_object_after_confirm_frames(self):
        a = (track(1, 100), RED)
        for _ in range(CONFIRM_FRAMES - 1):
            self.assertEqual(self.clk.step([a]), {})
        self.assertEqual(self.mem.objects, {})
        self.assertEqual(self.clk.step([a]), {1: 1})
        self.assertEqual(self.clk.step([a]), {1: 1})
        self.assertEqual(len(self.mem.objects), 1)

    def test_one_frame_misclassification_creates_nothing(self):
        person = (track(1, 100), RED)
        self.clk.confirm([person])
        # The same tracker ID is labelled "dog" for one frame: same object, label voted
        self.assertEqual(self.clk.labels([(track(1, 100, label="dog"), RED)]), {1: (1, "person")})
        self.assertEqual(self.clk.step([person]), {1: 1})
        # A one-frame ghost elsewhere never becomes an object either
        self.clk.step([person, (track(7, 400, label="chair"), GREEN)])
        for _ in range(CONFIRM_FRAMES):
            self.clk.step([person])
        self.assertEqual(list(self.mem.objects), [1])
        self.assertEqual(self.mem.pending, {})

    def test_count_must_be_consecutive(self):
        a = (track(1, 100), RED)
        for _ in range(CONFIRM_FRAMES - 1):
            self.clk.step([a])
        self.clk.step([])  # missed one frame: start over
        for _ in range(CONFIRM_FRAMES - 1):
            self.assertEqual(self.clk.step([a]), {})
        self.assertEqual(self.clk.step([a]), {1: 1})

    def test_label_change_restarts_count(self):
        for _ in range(CONFIRM_FRAMES - 1):
            self.clk.step([(track(1, 100), RED)])
        for _ in range(CONFIRM_FRAMES - 1):
            self.assertEqual(self.clk.step([(track(1, 100, label="dog"), RED)]), {})
        self.assertEqual(self.clk.step([(track(1, 100, label="dog"), RED)]), {1: 1})
        self.assertEqual(self.mem.objects[1]["label"], "dog")


class TestReconnection(unittest.TestCase):
    def setUp(self):
        self.mem = ObjectMemory(max_distance=MAX_130PX)
        self.clk = Clock(self.mem)

    def test_keeps_id_for_same_track(self):
        a = (track(1, 100), RED)
        self.clk.confirm([a])
        for _ in range(20):
            self.assertEqual(self.clk.step([a]), {1: 1})

    def test_reconnects_new_track_id_immediately(self):
        self.clk.confirm([(track(1, 100), RED)])
        self.clk.step([])
        self.clk.step([])
        # New tracker ID nearby: same object, no confirmation wait
        self.assertEqual(self.clk.step([(track(9, 130), RED)]), {9: 1})
        self.assertEqual(self.mem.tracker_to_object, {(0, 9): 1})

    def test_two_same_label_objects_swapped(self):
        """Lost side by side, back with new tracker IDs on each other's side."""
        self.mem.appearance = True
        ids = self.clk.confirm([(track(1, 200), RED), (track(2, 300), BLUE)])
        red_id, blue_id = ids[1], ids[2]
        self.clk.step([])
        ids = self.clk.step([(track(3, 300), RED), (track(4, 200), BLUE)])
        self.assertEqual(ids, {3: red_id, 4: blue_id})
        self.assertTrue(self.mem.objects[red_id]["visible"])
        self.assertEqual(self.mem.objects[red_id]["position"], (300, 150))

    def test_swap_needs_appearance(self):
        """Same scene with appearance off (the default): the IDs follow position and swap."""
        mem = ObjectMemory(max_distance=MAX_130PX)
        clk = Clock(mem)
        ids = clk.confirm([(track(1, 200), RED), (track(2, 270), BLUE)])
        clk.step([])
        ids2 = clk.step([(track(3, 270), RED), (track(4, 200), BLUE)])
        self.assertEqual(ids2, {3: ids[2], 4: ids[1]})

    def test_swap_without_frames_falls_back_to_position(self):
        mem = ObjectMemory(max_distance=MAX_130PX, frame_size=(W, H), appearance=True)
        clk = Clock(mem)
        ids = clk.confirm([(track(1, 200), RED), (track(2, 270), BLUE)], use_frame=False)
        clk.step([], use_frame=False)
        ids2 = clk.step([(track(3, 210), RED), (track(4, 260), BLUE)], use_frame=False)
        self.assertEqual(ids2, {3: ids[1], 4: ids[2]})

    def test_hungarian_beats_greedy(self):
        """Greedy would give track 3 to A (45 px) and leave 4 too far from B (160 px)."""
        mem = ObjectMemory(appearance_weight=0.0, max_distance=MAX_130PX)
        clk = Clock(mem)
        ids = clk.confirm([(track(1, 200), RED), (track(2, 300), RED)])
        a, b = ids[1], ids[2]
        clk.step([])
        ids2 = clk.step([(track(3, 245), RED), (track(4, 140), RED)])
        self.assertEqual(ids2, {3: b, 4: a})

    def test_rejects_different_appearance(self):
        """Close enough by position, but a different colour: cost above MAX_COST."""
        self.mem.appearance = True
        a_id = self.clk.confirm([(track(1, 200), RED)])[1]
        self.clk.step([])
        intruder = (track(5, 260), GREEN)
        self.assertEqual(self.clk.step([intruder]), {})
        ids = self.clk.confirm([intruder])
        self.assertNotEqual(ids[5], a_id)
        self.assertEqual(len(self.mem.objects), 2)

    def test_pending_track_can_reconnect_later(self):
        """A track that starts far away still reconnects once it comes close."""
        a_id = self.clk.confirm([(track(1, 100), RED)])[1]
        self.clk.step([])
        self.assertEqual(self.clk.step([(track(2, 300), RED)]), {})  # 200 px: too far
        self.assertEqual(self.clk.step([(track(2, 200), RED)]), {2: a_id})
        self.assertEqual(len(self.mem.objects), 1)

    def test_rejects_other_label_far_and_old(self):
        a_id = self.clk.confirm([(track(1, 100), RED)])[1]
        self.clk.step([])
        self.assertEqual(self.clk.step([(track(2, 100, label="dog"), RED)]), {})
        self.assertEqual(self.clk.step([(track(3, 100 + 140), RED)]), {})
        self.clk.step([], dt=self.mem.max_gap + 1)
        self.assertEqual(self.clk.step([(track(4, 100), RED)]), {})
        self.assertNotIn(a_id, self.clk.confirm([(track(4, 100), RED)]).values())

    def test_appearance_off_by_default(self):
        self.assertFalse(ObjectMemory().appearance)
        self.clk.confirm([(track(1, 200), RED)])
        self.assertIsNone(self.mem.objects[1]["hist"])
        self.clk.step([])
        # A different colour at the same place reconnects when appearance is off
        self.assertEqual(self.clk.step([(track(5, 210), GREEN)]), {5: 1})

    def test_hidden_20s_keeps_id(self):
        """Default MAX_GAP (120 s): put back near the same place after 20 s or 100 s."""
        mem = ObjectMemory()
        clk = Clock(mem)
        oid = clk.confirm([(track(1, 200), RED)])[1]
        clk.step([], dt=20)
        self.assertEqual(clk.step([(track(2, 210), RED)]), {2: oid})
        clk.step([], dt=100)
        self.assertEqual(clk.step([(track(3, 205), RED)]), {3: oid})
        clk.step([], dt=121)
        self.assertEqual(clk.step([(track(4, 205), RED)]), {})  # beyond max_gap: pending

    def test_cameras_are_independent(self):
        ids0 = self.clk.confirm([(track(1, 100), RED)], camera=0)
        self.clk.step([], camera=0)
        # Same tracker ID and position on camera 1: a different object
        ids1 = self.clk.confirm([(track(1, 100), RED)], camera=1)
        self.assertNotEqual(ids0[1], ids1[1])
        self.assertEqual(self.mem.objects[ids1[1]]["camera"], 1)

    def test_distance_is_relative_to_frame_size(self):
        """The same scene at 1x, 2x, 3x resolution makes the same decisions."""
        for scale in (1, 2, 3):
            size = (W * scale, H * scale)
            for use_frame in (True, False):
                mem = ObjectMemory(max_distance=MAX_130PX, frame_size=size)
                clk = Clock(mem, size=size)

                def box(tid, cx):
                    return (track(tid, cx * scale, cy=150 * scale, half=20 * scale), RED)

                oid = clk.confirm([box(1, 100)], use_frame=use_frame)[1]
                clk.step([], use_frame=use_frame)
                # 140 px (scaled) is beyond 130 px: not reconnected
                self.assertEqual(clk.step([box(2, 240)], use_frame=use_frame), {})
                # 120 px (scaled) is within: reconnected
                self.assertEqual(clk.step([box(3, 220)], use_frame=use_frame), {3: oid},
                                 (scale, use_frame))


class TestLabels(unittest.TestCase):
    def setUp(self):
        self.mem = ObjectMemory()
        self.clk = Clock(self.mem)

    @staticmethod
    def phone(tid=1, label="cell phone", cx=200):
        return (track(tid, cx, label=label), BLUE)

    def test_majority(self):
        self.assertEqual(majority(["a", "b", "a"]), "a")
        self.assertEqual(majority(["a", "b", "b", "a"]), "a")  # tie: most recent
        self.assertEqual(majority(["a", "b"]), "b")

    def test_flicker_within_group_keeps_id_and_label(self):
        self.clk.confirm([self.phone()])
        for _ in range(3):
            self.assertEqual(self.clk.labels([self.phone(label="remote")]), {1: (1, "cell phone")})
        self.assertEqual(self.clk.labels([self.phone()]), {1: (1, "cell phone")})
        self.assertEqual(list(self.mem.objects), [1])

    def test_majority_label_follows_a_lasting_change(self):
        self.clk.confirm([self.phone()])
        shown = [self.clk.labels([self.phone(label="remote")])[1] for _ in range(12)]
        self.assertEqual({oid for oid, _ in shown}, {1})
        self.assertEqual(shown[0][1], "cell phone")
        self.assertEqual(shown[-1][1], "remote")

    def test_history_is_bounded(self):
        mem = ObjectMemory(label_history=4)
        clk = Clock(mem)
        clk.confirm([self.phone()])
        for _ in range(3):
            clk.step([self.phone(label="remote")])
        self.assertEqual(list(mem.objects[1]["labels"]), ["cell phone"] + ["remote"] * 3)
        self.assertEqual(mem.objects[1]["label"], "remote")

    def test_new_track_confirms_through_flicker(self):
        for label in ["cell phone", "remote", "cell phone", "remote", "cell phone"]:
            ids = self.clk.labels([self.phone(label=label)])
        self.assertEqual(ids, {1: (1, "cell phone")})

    def test_reconnects_across_group(self):
        self.clk.confirm([self.phone()])
        self.clk.step([])
        self.assertEqual(self.clk.labels([self.phone(tid=2, label="remote", cx=220)]),
                         {2: (1, "cell phone")})

    def test_no_reconnect_across_groups(self):
        self.clk.confirm([self.phone()])
        self.clk.step([])
        cup = (track(2, 210, label="cup"), BLUE)
        self.assertEqual(self.clk.step([cup]), {})
        self.assertEqual(self.clk.confirm([cup]), {2: 2})

    def test_track_keeps_object_across_unrelated_labels(self):
        """Seen on this clip: one tracker track on a white mouse, labelled mouse/toilet
        alternately. It must stay one object, shown with the majority label."""
        self.clk.confirm([self.phone(label="mouse")])
        shown = [self.clk.labels([self.phone(label=lab)])[1]
                 for lab in ["toilet", "mouse", "toilet", "toilet", "mouse", "toilet"]]
        self.assertEqual({oid for oid, _ in shown}, {1})
        self.assertEqual(shown[0][1], "mouse")
        self.assertEqual(len(self.mem.objects), 1)

    def test_reconnects_with_a_label_from_its_history(self):
        """Lost as a "mouse" (majority), back as a "toilet": it was called that before."""
        self.clk.confirm([self.phone(label="mouse")])
        self.clk.step([self.phone(label="toilet")])
        self.clk.step([], dt=20)
        self.assertEqual(self.clk.labels([self.phone(tid=2, label="toilet", cx=210)]),
                         {2: (1, "mouse")})

    def test_no_reconnect_with_unseen_label(self):
        self.clk.confirm([self.phone()])
        self.clk.step([])
        self.assertEqual(self.clk.step([self.phone(tid=2, label="toilet", cx=210)]), {})


def detections(boxes):
    n = len(boxes)
    return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(n, 0.9, np.float32),
                      np.zeros(n, int), {0: "cell phone"})


class TestTrackerBuffer(unittest.TestCase):
    """Lost tracks are kept for track_buffer_s (3 s), whatever the frame rate."""

    BOX = [[100, 100, 160, 220]]

    def run_gap(self, fps, gap_s):
        tr = ByteTracker()
        t = 0.0
        for _ in range(int(fps)):  # visible for 1 s
            before = [x.track_id for x in tr.update(detections(self.BOX), now=t)]
            t += 1 / fps
        for _ in range(int(round(gap_s * fps))):  # hidden
            tr.update(detections([]), now=t)
            t += 1 / fps
        after = [x.track_id for x in tr.update(detections(self.BOX), now=t)]
        return before, after

    def test_same_id_within_buffer(self):
        for fps in (5, 15, 30):
            before, after = self.run_gap(fps, 2.6)
            self.assertEqual(before, after, fps)

    def test_new_id_after_buffer(self):
        for fps in (5, 15, 30):
            before, after = self.run_gap(fps, 3.6)
            self.assertNotEqual(before, after, fps)

    def test_frame_fallback_without_time(self):
        tr = ByteTracker(frame_rate=10)  # 3 s -> 30 frames
        for _ in range(10):
            ids = [x.track_id for x in tr.update(detections(self.BOX))]
        for _ in range(29):
            tr.update(detections([]))
        self.assertEqual([x.track_id for x in tr.update(detections(self.BOX))], ids)


if __name__ == "__main__":
    unittest.main()
