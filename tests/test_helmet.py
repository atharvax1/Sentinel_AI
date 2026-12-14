from sentinel.helmet import (
    associate_helmets,
    build_subjects,
    canonical_helmet_label,
    confirmed_no_helmet,
    violation_owner,
)


def _person(track_id, box):
    return {"name": "person", "track_id": track_id, "box": box, "confidence": 0.8}


def _bike(track_id, box):
    return {"name": "motorcycle", "track_id": track_id, "box": box, "confidence": 0.7}


def _car(track_id, box):
    return {"name": "car", "track_id": track_id, "box": box, "confidence": 0.9}


def test_class_names_ignore_case_and_stray_spaces():
    assert canonical_helmet_label("  Without helmet") == "no_helmet"
    assert canonical_helmet_label("With helmet") == "helmet"
    assert canonical_helmet_label("WITH_HELMET") == "helmet"
    assert canonical_helmet_label("without_helmet") == "no_helmet"
    assert canonical_helmet_label("USING_MOBILE") is None


def test_head_detection_counts_and_a_detection_at_the_feet_does_not():
    subjects = build_subjects([_person(1, (100, 100, 180, 300))], 640, 360)
    assert len(subjects) == 1
    matched = associate_helmets(subjects, [{
        "label": "helmet", "confidence": 0.8, "box": (120, 100, 150, 140),
    }])
    assert matched[1]["label"] == "helmet"
    missed = associate_helmets(subjects, [{
        "label": "no_helmet", "confidence": 0.9, "box": (120, 240, 160, 290),
    }])
    assert missed == {}


def test_driver_inside_a_car_is_not_a_helmet_subject():
    detections = [
        _car(2, (50, 80, 250, 320)),
        _person(1, (100, 100, 160, 220)),
    ]
    assert build_subjects(detections, 640, 360) == []


def test_rider_is_attributed_to_the_motorcycle():
    person = _person(1, (110, 80, 170, 230))
    bike = _bike(5, (100, 200, 180, 320))
    subjects = build_subjects([person, bike], 640, 360)
    owner = violation_owner(subjects[0] if subjects[0]["track_id"] == 1 else subjects[1], subjects)
    assert owner["track_id"] == 5
    assert owner["name"] == "motorcycle"


def test_no_helmet_needs_repeated_recent_detections():
    votes = [(1, "no_helmet"), (2, "no_helmet"), (4, "no_helmet")]
    assert confirmed_no_helmet(votes, frame_no=4, needed=3, window=8)
    broken = [(1, "no_helmet"), (2, "helmet"), (3, "no_helmet"), (4, "no_helmet")]
    assert not confirmed_no_helmet(broken, frame_no=4, needed=3, window=8)
    stale = [(1, "no_helmet"), (10, "no_helmet")]
    assert not confirmed_no_helmet(stale, frame_no=10, needed=3, window=8)
