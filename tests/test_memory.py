"""Unit tests for ObjectMemory: confirmation, appearance and Hungarian reconnection.

Run: python -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory import CONFIRM_FRAMES, ObjectMemory, bhattacharyya, color_histogram  # noqa: E402
from tracker import Track  # noqa: E402

RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)  # BGR
H, W = 300, 600


def track(tid, cx, label="person", cy=150, half=20):
    return Track(track_id=tid, box=(cx - half, cy - half, cx + half, cy + half),
                 class_id=0, label=label, score=0.9)


def render(objs):
    """Grey frame with each (track, colour) box painted in its colour."""
    frame = np.full((H, W, 3), 128, np.uint8)
    for t, color in objs:
        x1, y1, x2, y2 = t.box
        frame[y1:y2, x1:x2] = color
    return frame


class Clock:
    """Feeds frames to a memory at 10 fps, silencing its prints."""

    def __init__(self, memory):
        self.memory, self.now = memory, 0.0

    def step(self, objs, camera=0, use_frame=True, dt=0.1):
        self.now += dt
        frame = render(objs) if use_frame else None
        with contextlib.redirect_stdout(io.StringIO()):
            out = self.memory.update([t for t, _ in objs], self.now, camera=camera, frame=frame)
        return {d["track_id"]: d["object_id"] for d in out}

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
        mem = ObjectMemory(hist_alpha=0.5)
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
        # The same tracker ID is labelled "dog" for one frame, then person again
        self.assertEqual(self.clk.step([(track(1, 100, label="dog"), RED)]), {})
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
        self.mem = ObjectMemory()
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
        ids = self.clk.confirm([(track(1, 200), RED), (track(2, 300), BLUE)])
        red_id, blue_id = ids[1], ids[2]
        self.clk.step([])
        ids = self.clk.step([(track(3, 300), RED), (track(4, 200), BLUE)])
        self.assertEqual(ids, {3: red_id, 4: blue_id})
        self.assertTrue(self.mem.objects[red_id]["visible"])
        self.assertEqual(self.mem.objects[red_id]["position"], (300, 150))

    def test_swap_needs_appearance(self):
        """Same scene with position only: the IDs follow position and swap."""
        mem = ObjectMemory(appearance_weight=0.0)
        clk = Clock(mem)
        ids = clk.confirm([(track(1, 200), RED), (track(2, 270), BLUE)])
        clk.step([])
        ids2 = clk.step([(track(3, 270), RED), (track(4, 200), BLUE)])
        self.assertEqual(ids2, {3: ids[2], 4: ids[1]})

    def test_swap_without_frames_falls_back_to_position(self):
        ids = self.clk.confirm([(track(1, 200), RED), (track(2, 270), BLUE)], use_frame=False)
        self.clk.step([], use_frame=False)
        ids2 = self.clk.step([(track(3, 210), RED), (track(4, 260), BLUE)], use_frame=False)
        self.assertEqual(ids2, {3: ids[1], 4: ids[2]})

    def test_hungarian_beats_greedy(self):
        """Greedy would give track 3 to A (45 px) and leave 4 too far from B (160 px)."""
        mem = ObjectMemory(appearance_weight=0.0)
        clk = Clock(mem)
        ids = clk.confirm([(track(1, 200), RED), (track(2, 300), RED)])
        a, b = ids[1], ids[2]
        clk.step([])
        ids2 = clk.step([(track(3, 245), RED), (track(4, 140), RED)])
        self.assertEqual(ids2, {3: b, 4: a})

    def test_rejects_different_appearance(self):
        """Close enough by position, but a different colour: cost above MAX_COST."""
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

    def test_cameras_are_independent(self):
        ids0 = self.clk.confirm([(track(1, 100), RED)], camera=0)
        self.clk.step([], camera=0)
        # Same tracker ID and position on camera 1: a different object
        ids1 = self.clk.confirm([(track(1, 100), RED)], camera=1)
        self.assertNotEqual(ids0[1], ids1[1])
        self.assertEqual(self.mem.objects[ids1[1]]["camera"], 1)


if __name__ == "__main__":
    unittest.main()
