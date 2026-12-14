from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from sentinel.geometry import center_inside, head_zone, intersection_over_first

# The CCTV weights label the bare-head class with stray spaces ("  Without helmet").
# Match on the normalized words so a differently trained checkpoint still works.
_HELMET = {"helmet", "with helmet"}
_NO_HELMET = {"without helmet", "no helmet", "nohelmet"}
TWO_WHEELERS = {"motorcycle", "bicycle"}
# Large vehicles swallow drivers. "train" is included because the general
# detector sometimes calls a truck a train on low-resolution CCTV.
OCCUPANT_VEHICLES = {"car", "bus", "truck", "train"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def canonical_helmet_label(name):
    key = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    if key in _NO_HELMET:
        return "no_helmet"
    if key in _HELMET:
        return "helmet"
    return None


def class_name(names, cls_id):
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def linked_to_two_wheeler(person_box, bike_box):
    """A rider's body often sits above the motorcycle box, so overlap alone misses them."""
    if intersection_over_first(person_box, bike_box) >= 0.12:
        return True
    px1, py1, px2, py2 = person_box
    bx1, by1, bx2, by2 = bike_box
    cx = (float(px1) + float(px2)) / 2.0
    bw = max(1.0, float(bx2) - float(bx1))
    bh = max(1.0, float(by2) - float(by1))
    horizontal = (bx1 - 0.25 * bw) <= cx <= (bx2 + 0.25 * bw)
    vertical = (by1 - 0.20 * bh) <= float(py2) <= (by2 + 0.15 * bh)
    return horizontal and vertical


def is_occupant(person_box, vehicle_boxes, ratio=0.45):
    return any(intersection_over_first(person_box, vehicle) >= ratio for vehicle in vehicle_boxes)


def build_subjects(detections, width, height, min_person_height=36):
    """Head zones for people and two-wheelers. Drivers inside a car or truck are left out."""
    four_boxes = [d["box"] for d in detections if d["name"] in OCCUPANT_VEHICLES]
    two_boxes = [d["box"] for d in detections if d["name"] in TWO_WHEELERS]
    subjects = []
    for det in detections:
        name = det["name"]
        box = det["box"]
        if name in TWO_WHEELERS:
            subjects.append({
                **det,
                "zone": head_zone(box, "two_wheeler", width, height),
                "on_bike": True,
            })
            continue
        if name != "person":
            continue
        if (box[3] - box[1]) < min_person_height:
            continue
        on_bike = any(linked_to_two_wheeler(box, bike) for bike in two_boxes)
        if is_occupant(box, four_boxes) and not on_bike:
            continue
        subjects.append({
            **det,
            "zone": head_zone(box, "person", width, height),
            "on_bike": on_bike,
        })
    return subjects


def associate_helmets(subjects, helmet_boxes):
    """Keep a helmet box only when its center lies in a rider head zone.

    The smallest containing zone wins, which prefers a person's head over the
    large region above a motorcycle. A stronger detection replaces a weaker one.
    """
    matches = {}
    for det in helmet_boxes:
        best = None
        best_area = None
        for subject in subjects:
            zone = subject["zone"]
            if not center_inside(det["box"], zone):
                continue
            area = max(1, (zone[2] - zone[0]) * (zone[3] - zone[1]))
            if best is None or area < best_area:
                best = subject
                best_area = area
        if best is None:
            continue
        track_id = best["track_id"]
        previous = matches.get(track_id)
        if previous is None or det["confidence"] > previous["confidence"]:
            matches[track_id] = {
                "label": det["label"],
                "confidence": det["confidence"],
                "head_box": det["box"],
                "subject": best,
            }
    return matches


def violation_owner(subject, subjects):
    """Attribute a person on a detected bike to that bike; otherwise keep the person."""
    if subject["name"] in TWO_WHEELERS:
        return subject
    best = None
    for other in subjects:
        if other["name"] not in TWO_WHEELERS:
            continue
        if linked_to_two_wheeler(subject["box"], other["box"]):
            best = other
            break
    return best or subject


def confirmed_no_helmet(votes, frame_no, needed=3, window=8):
    recent = [(frame, label) for frame, label in votes if frame_no - frame <= window]
    if len(recent) < needed:
        return False
    return all(label == "no_helmet" for _, label in recent[-needed:])


def resolve_project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return PROJECT_ROOT / path


def _valid_weights(path):
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    with path.open("rb") as handle:
        return handle.read(2) == b"PK"


def ensure_weights(path, url):
    destination = resolve_project_path(path)
    if _valid_weights(destination):
        return destination
    if not url:
        raise FileNotFoundError(f"Helmet weights not found at {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "sentinel-ai/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if not _valid_weights(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Download from {url} was not a model file")
    temporary.replace(destination)
    return destination


class HelmetDetector:
    def __init__(self, cfg):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.error = None
        self.model = None
        self.confidence = float(cfg.get("confidence", 0.35))
        self.violation_confidence = float(cfg.get("violation_confidence", 0.45))
        self.image_size = int(cfg.get("image_size", 960))
        self.confirm_frames = int(cfg.get("confirm_frames", 3))
        self.confirm_window = int(cfg.get("confirm_window", 8))
        self.min_person_height = int(cfg.get("min_person_height", 36))
        self.require_two_wheeler = bool(cfg.get("require_two_wheeler", False))
        if not self.enabled:
            return
        try:
            from ultralytics import YOLO

            weights = ensure_weights(cfg.get("model", "models/helmet_yolov8n.pt"), cfg.get("url"))
            self.model = YOLO(str(weights))
        except Exception as exc:
            self.enabled = False
            self.error = (
                "Helmet checks are off because the helmet model could not be loaded "
                f"({exc}). Vehicle monitoring is still running."
            )

    def detect(self, frame):
        if not self.enabled or self.model is None:
            return []
        # One threshold for the network call; no-helmet boxes are filtered again below.
        floor = min(self.confidence, self.violation_confidence)
        result = self.model.predict(frame, conf=floor, imgsz=self.image_size, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        names = result.names if result.names else self.model.names
        found = []
        for box in boxes:
            label = canonical_helmet_label(class_name(names, int(box.cls[0].item())))
            if label is None:
                continue
            confidence = float(box.conf[0].item())
            minimum = self.violation_confidence if label == "no_helmet" else self.confidence
            if confidence < minimum:
                continue
            found.append({
                "label": label,
                "confidence": confidence,
                "box": tuple(float(v) for v in box.xyxy[0].tolist()),
            })
        return found
