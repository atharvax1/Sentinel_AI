from __future__ import annotations

import math


def signed_distance(point, line):
    """Signed distance from a point to the infinite line through the segment."""
    px, py = float(point[0]), float(point[1])
    x1, y1, x2, y2 = (float(v) for v in line)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0
    return (dx * (py - y1) - dy * (px - x1)) / length


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def crossed_line(previous, current, line, min_pixels=1.0):
    """True when the movement segment crosses the finite stop-line segment.

    Touching the line, travelling along it, or crossing its infinite extension
    does not count. Both endpoints must sit on opposite sides of both segments.
    """
    p0 = (float(previous[0]), float(previous[1]))
    p1 = (float(current[0]), float(current[1]))
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < min_pixels:
        return False
    q0 = (float(line[0]), float(line[1]))
    q1 = (float(line[2]), float(line[3]))
    o1 = _orient(p0, p1, q0)
    o2 = _orient(p0, p1, q1)
    o3 = _orient(q0, q1, p0)
    o4 = _orient(q0, q1, p1)
    if o1 == 0 or o2 == 0 or o3 == 0 or o4 == 0:
        return False
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def direction_cosine(dx, dy, expected_dx, expected_dy):
    actual = math.hypot(dx, dy)
    expected = math.hypot(expected_dx, expected_dy)
    denom = actual * expected
    if denom == 0:
        return 1.0
    return (dx * expected_dx + dy * expected_dy) / denom


def road_point(box):
    """Bottom-center of a box: the point that meets the road, not the roof."""
    x1, y1, x2, y2 = box
    return ((float(x1) + float(x2)) / 2.0, float(y2))


def clamp_box(box, width, height):
    x1, y1, x2, y2 = (float(v) for v in box)
    left = max(0, min(width - 1, int(round(min(x1, x2)))))
    top = max(0, min(height - 1, int(round(min(y1, y2)))))
    right = max(0, min(width - 1, int(round(max(x1, x2)))))
    bottom = max(0, min(height - 1, int(round(max(y1, y2)))))
    return left, top, right, bottom


def head_zone(box, kind, width, height):
    """Region where a rider's head sits relative to a person or two-wheeler box."""
    x1, y1, x2, y2 = (float(v) for v in box)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if kind == "person":
        zone = (x1 - 0.10 * bw, y1 - 0.15 * bh, x2 + 0.10 * bw, y1 + 0.42 * bh)
    else:
        zone = (x1 - 0.20 * bw, y1 - 0.90 * bh, x2 + 0.20 * bw, y1 + 0.45 * bh)
    return clamp_box(zone, width, height)


def box_center(box):
    x1, y1, x2, y2 = box
    return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def center_inside(inner, zone):
    cx, cy = box_center(inner)
    x1, y1, x2, y2 = zone
    return x1 <= cx <= x2 and y1 <= cy <= y2


def intersection_over_first(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    if area <= 0:
        return 0.0
    overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return overlap / area


class LineCrossingTracker:
    """Remember which side of the line a track was on, and fire once it changes.

    Consecutive frames are a poor test: a slow vehicle can sit on the line for
    several frames, and integer box edges jitter by a pixel or two. A crossing
    counts only after the road point was clearly on one side and is now clearly
    on the other, and the path between those points meets the finite segment.
    """

    def __init__(self, clear_pixels=3.0):
        self.clear_pixels = float(clear_pixels)
        self._side = {}
        self._point = {}
        self._fired = set()

    def forget(self, track_id):
        self._side.pop(track_id, None)
        self._point.pop(track_id, None)
        self._fired.discard(track_id)

    def update(self, track_id, point, line):
        if track_id in self._fired:
            return False
        dist = signed_distance(point, line)
        if abs(dist) < self.clear_pixels:
            return False
        side = 1 if dist > 0 else -1
        prev_side = self._side.get(track_id)
        prev_point = self._point.get(track_id)
        self._side[track_id] = side
        self._point[track_id] = (float(point[0]), float(point[1]))
        if prev_side is None or prev_point is None or prev_side == side:
            return False
        if not crossed_line(prev_point, point, line, min_pixels=0):
            return False
        self._fired.add(track_id)
        return True
