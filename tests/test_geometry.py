from sentinel.geometry import (
    LineCrossingTracker,
    crossed_line,
    direction_cosine,
    road_point,
)
from sentinel.video_io import frames_per_second


def test_crosses_horizontal_line():
    assert crossed_line((10, 10), (10, 30), (0, 20, 50, 20))


def test_does_not_cross_when_both_points_stay_on_one_side():
    assert not crossed_line((10, 10), (20, 12), (0, 20, 50, 20))


def test_touching_or_riding_the_line_is_not_a_crossing():
    assert not crossed_line((10, 10), (10, 20), (0, 20, 50, 20))
    assert not crossed_line((10, 20), (40, 20), (0, 20, 50, 20))


def test_crossing_the_infinite_extension_does_not_count():
    assert not crossed_line((80, 10), (80, 30), (0, 20, 50, 20))


def test_slow_crossing_fires_once_the_vehicle_is_clear_of_the_line():
    tracker = LineCrossingTracker(clear_pixels=3)
    line = (0, 20, 50, 20)
    assert not tracker.update(1, (10, 10), line)
    assert not tracker.update(1, (10, 18), line)
    assert not tracker.update(1, (10, 22), line)
    assert tracker.update(1, (10, 30), line)
    assert not tracker.update(1, (10, 40), line)


def test_jitter_around_the_line_does_not_fire():
    tracker = LineCrossingTracker(clear_pixels=3)
    line = (0, 20, 50, 20)
    assert not tracker.update(7, (10, 18), line)
    assert not tracker.update(7, (10, 22), line)
    assert not tracker.update(7, (10, 19), line)


def test_path_outside_the_segment_does_not_fire():
    tracker = LineCrossingTracker(clear_pixels=3)
    line = (0, 20, 50, 20)
    assert not tracker.update(3, (80, 10), line)
    assert not tracker.update(3, (80, 30), line)


def test_road_point_is_the_bottom_center():
    assert road_point((10, 20, 30, 80)) == (20.0, 80.0)


def test_direction_cosine_flags_the_opposite_direction():
    assert direction_cosine(-20, 0, 1, 0) < -0.25
    assert direction_cosine(20, 0, 1, 0) > 0.9
    assert direction_cosine(0, 0, 1, 0) == 1.0


def test_missing_frame_rate_falls_back_to_25():
    assert frames_per_second(0) == 25
    assert frames_per_second(float("nan")) == 25
    assert frames_per_second(30) == 30
