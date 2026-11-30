"""Threaded frame capture, one thread per camera or video file.

Live sources (camera index, /dev/video*, rtsp:// ...) keep only the newest
frame, so a slow pipeline processes fresh frames instead of building a backlog.
Video files hand over every frame in order (the reader waits for the pipeline),
so a recorded clip gives the same result however fast the board is.
"""

import os
import queue
import threading

import cv2

WEBCAM_FOURCC = "MJPG"  # compressed over USB: 640x480 @ 30 fps without bandwidth limits
WEBCAM_SIZE = (640, 480)
WEBCAM_FPS = 30


def is_device(source):
    """Camera index or /dev/video* path (not a file, URL or stream)."""
    return isinstance(source, int) or str(source).startswith("/dev/video")


def configure_webcam(cap, fourcc=WEBCAM_FOURCC, size=WEBCAM_SIZE, fps=WEBCAM_FPS):
    """Request MJPEG at size/fps (FOURCC first: some drivers reset the format).

    Returns what the driver actually granted: (fourcc, width, height, fps).
    """
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, fps)
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    granted = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    return (granted, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS))


def parse_source(text):
    """'0' -> camera index 0, anything else -> path/URL."""
    return int(text) if text.isdigit() else text


class CameraThread(threading.Thread):
    def __init__(self, source, name="cam"):
        super().__init__(daemon=True, name=name)
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open source {source!r}")
        if is_device(source):
            fourcc, w, h, fps = configure_webcam(self.cap)
            print(f"{name}: {fourcc} {w}x{h} @ {fps:g} fps", flush=True)
        self.live = not (isinstance(source, str) and os.path.isfile(source))
        self.dropped = 0  # live frames replaced before the pipeline took them
        self._queue = queue.Queue(maxsize=1)
        self._halt = threading.Event()

    def run(self):
        try:
            while not self._halt.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                if self.live:
                    try:
                        self._queue.get_nowait()  # discard the stale frame
                        self.dropped += 1
                    except queue.Empty:
                        pass
                    self._queue.put_nowait(frame)  # we are the only producer
                else:
                    self._put(frame)
        finally:
            self.cap.release()
            self._put(None)  # end-of-stream marker

    def _put(self, item):
        while not self._halt.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def read(self):
        """Next frame (blocks), or None once the source has ended."""
        return self._queue.get()

    def stop(self):
        self._halt.set()
        self.join(timeout=2)
