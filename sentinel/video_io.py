from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

_FOURCC = None


def frames_per_second(value, default=25.0):
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return default
    # NaN is truthy, so `fps or 25` does not catch a missing frame rate.
    if fps != fps or fps < 1 or fps > 240:
        return default
    return fps


def _probe_fourcc():
    global _FOURCC
    if _FOURCC:
        return _FOURCC
    blank = np.zeros((32, 32, 3), dtype=np.uint8)
    for code in ("avc1", "mp4v"):
        path = Path(tempfile.gettempdir()) / f"sentinel_codec_{code}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), 10, (32, 32))
        if not writer.isOpened():
            writer.release()
            path.unlink(missing_ok=True)
            continue
        writer.write(blank)
        writer.release()
        capture = cv2.VideoCapture(str(path))
        readable = capture.isOpened() and capture.read()[0]
        capture.release()
        path.unlink(missing_ok=True)
        if readable:
            _FOURCC = code
            return code
    _FOURCC = "mp4v"
    return _FOURCC


def open_writer(path, fps, size):
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame size: {size}")
    code = _probe_fourcc()
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*code), frames_per_second(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open a video writer for {path}")
    return writer
