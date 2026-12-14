from __future__ import annotations

import csv
import math
import time
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from sentinel.geometry import LineCrossingTracker, direction_cosine, road_point
from sentinel.helmet import (
    HelmetDetector,
    TWO_WHEELERS,
    associate_helmets,
    build_subjects,
    class_name,
    confirmed_no_helmet,
    resolve_project_path,
    violation_owner,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path="config.yaml"):
    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def apply_overrides(config, overrides):
    if not overrides:
        return config
    merged = dict(config)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = apply_overrides(merged[key], value)
        else:
            merged[key] = value
    return merged


def _draw_label(image, text, origin, color):
    x, y = int(origin[0]), int(origin[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.5, 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(height + 4, y)
    x = max(0, min(x, image.shape[1] - width - 4))
    cv2.rectangle(image, (x, y - height - 4), (x + width + 4, y + baseline), color, -1)
    cv2.putText(
        image, text, (x + 2, y - 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


class SentinelMonitor:
    def __init__(self, config_path="config.yaml", output_root="outputs", overrides=None):
        self.cfg = apply_overrides(load_config(config_path), overrides)
        model_path = resolve_project_path(self.cfg.get("model", "yolov8n.pt"))
        self.model = YOLO(str(model_path if model_path.exists() else self.cfg.get("model", "yolov8n.pt")))
        self.helmet = HelmetDetector(self.cfg.get("helmet"))
        self.warnings = [self.helmet.error] if self.helmet.error else []
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(output_root) / f"run_{stamp}"
        self.evidence_dir = self.output_dir / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "violations.csv"
        self.class_names = self.model.names
        self.allowed_names = set(self.cfg.get("vehicle_classes") or [])
        self.history = defaultdict(lambda: deque(maxlen=20))
        self.last_seen = {}
        self.last_event = {}
        self.event_count = 0
        self.rule_counts = Counter()
        self.crossings = LineCrossingTracker(float(self.cfg.get("line_clear_pixels", 3)))
        self.helmet_votes = defaultdict(lambda: deque(maxlen=12))
        self.helmet_reported = set()
        self.helmet_latch = {}
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                ["timestamp", "frame", "track_id", "rule", "vehicle_class",
                 "confidence", "evidence_image"]
            )

    def _track_id(self, box):
        if box.id is None:
            return None
        try:
            value = int(box.id[0].item())
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        return value if value >= 0 else None

    def _forget_track(self, track_id):
        self.history.pop(track_id, None)
        self.last_seen.pop(track_id, None)
        self.helmet_votes.pop(track_id, None)
        self.helmet_latch.pop(track_id, None)
        self.crossings.forget(track_id)

    def _prune_tracks(self, frame_no):
        if frame_no % 30 != 0:
            return
        stale = [track_id for track_id, seen in self.last_seen.items() if frame_no - seen > 45]
        for track_id in stale:
            self._forget_track(track_id)

    def _record(self, frame, frame_no, event):
        rule = event["rule"]
        track_id = event["track_id"]
        key = (track_id, rule)
        # Line crossings and helmet flags are one event per track. Wrong-way
        # can continue, so it uses a time cooldown instead.
        if rule == "possible_wrong_way":
            cooldown = float(self.cfg.get("event_cooldown_seconds", 8))
            if time.time() - self.last_event.get(key, 0) < cooldown:
                return False
            self.last_event[key] = time.time()
        elif key in self.last_event:
            return False
        else:
            self.last_event[key] = 0

        self.event_count += 1
        self.rule_counts[rule] += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.evidence_dir / f"{stamp}_id{track_id}_{rule}.jpg"
        cv2.imwrite(str(image_path), frame)
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([
                datetime.now().isoformat(timespec="seconds"), frame_no, track_id, rule,
                event["name"], f"{event['confidence']:.3f}", str(image_path),
            ])
        return True

    def _motion_events(self, det, frame_shape, line, line_enabled):
        events = []
        point = road_point(det["box"])
        track_id = det["track_id"]
        hist = self.history[track_id]
        height = frame_shape[0]
        if hist:
            step = math.hypot(point[0] - hist[-1][0], point[1] - hist[-1][1])
            if step > max(48.0, 0.45 * height):
                hist.clear()
                self.crossings.forget(track_id)
        if line_enabled and self.crossings.update(track_id, point, line):
            events.append({
                "track_id": track_id,
                "rule": "stop_line_crossing",
                "name": det["name"],
                "confidence": det["confidence"],
            })
        hist.append(point)
        wrong_way = self.cfg.get("wrong_way") or {}
        needed = int(self.cfg.get("min_track_history", 5))
        if wrong_way.get("enabled", False) and len(hist) >= needed:
            dx = point[0] - hist[0][0]
            dy = point[1] - hist[0][1]
            cosine = direction_cosine(
                dx, dy, float(wrong_way.get("expected_dx", 1)), float(wrong_way.get("expected_dy", 0))
            )
            moved = math.hypot(dx, dy)
            if moved >= float(wrong_way.get("min_pixels", 18)) and cosine < float(
                wrong_way.get("cosine_threshold", -0.25)
            ):
                events.append({
                    "track_id": track_id,
                    "rule": "possible_wrong_way",
                    "name": det["name"],
                    "confidence": det["confidence"],
                })
        return events

    def _helmet_events(self, frame, tracked, frame_no):
        if not self.helmet.enabled:
            return [], {}
        height, width = frame.shape[:2]
        subjects = build_subjects(
            tracked, width, height, min_person_height=self.helmet.min_person_height
        )
        if not subjects:
            return [], {}
        matches = associate_helmets(subjects, self.helmet.detect(frame))
        by_id = {subject["track_id"]: subject for subject in subjects}
        grouped = {}
        for track_id, match in matches.items():
            subject = by_id.get(track_id) or match["subject"]
            owner = violation_owner(subject, subjects)
            current = grouped.get(owner["track_id"])
            if current is None or match["confidence"] > current["match"]["confidence"]:
                grouped[owner["track_id"]] = {"owner": owner, "match": match}

        display = {}
        events = []
        for owner_id, item in grouped.items():
            match = item["match"]
            owner = item["owner"]
            display[owner_id] = {
                "label": match["label"],
                "confidence": match["confidence"],
                "head_box": match["head_box"],
            }
            self.helmet_votes[owner_id].append((frame_no, match["label"]))
            if match["label"] != "no_helmet" or owner_id in self.helmet_reported:
                continue
            if self.helmet.require_two_wheeler and owner["name"] not in TWO_WHEELERS:
                continue
            if not confirmed_no_helmet(
                self.helmet_votes[owner_id],
                frame_no,
                self.helmet.confirm_frames,
                self.helmet.confirm_window,
            ):
                continue
            self.helmet_reported.add(owner_id)
            events.append({
                "track_id": owner_id,
                "rule": "no_helmet",
                "name": owner["name"],
                "confidence": match["confidence"],
            })
        return events, display

    def _draw(self, annotated, tracked, events, display, frame_no):
        alerts = {}
        for event in events:
            alerts.setdefault(event["track_id"], []).append(event["rule"])
        seen_heads = set()
        for det in tracked:
            track_id = det["track_id"]
            status = display.get(track_id)
            if status is None:
                latched = self.helmet_latch.get(track_id)
                if latched and frame_no - latched[0] <= 8:
                    status = latched[1]
            else:
                self.helmet_latch[track_id] = (frame_no, status)
            draw_person = det["name"] == "person" and status is not None
            if det["name"] not in self.allowed_names and not draw_person:
                continue
            rules = alerts.get(track_id, [])
            color = (0, 0, 255) if rules or (status and status["label"] == "no_helmet") else (40, 200, 40)
            label = f"{det['name']} #{track_id}"
            if "stop_line_crossing" in rules:
                label += " | line crossing"
            if "possible_wrong_way" in rules:
                label += " | possible wrong way"
            if status:
                label += " | no helmet" if status["label"] == "no_helmet" else " | helmet"
            x1, y1, x2, y2 = (int(round(v)) for v in det["box"])
            contact = road_point(det["box"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (int(contact[0]), int(contact[1])), 4, color, -1)
            _draw_label(annotated, label, (x1, y1 - 6), color)
            if status and track_id not in seen_heads:
                seen_heads.add(track_id)
                hx1, hy1, hx2, hy2 = (int(round(v)) for v in status["head_box"])
                head_color = (0, 0, 255) if status["label"] == "no_helmet" else (40, 200, 40)
                cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), head_color, 2)
        return annotated

    def process_frame(self, frame, frame_no=0):
        height, width = frame.shape[:2]
        annotated = frame.copy()
        line_cfg = self.cfg.get("stop_line") or {}
        line_enabled = bool(line_cfg.get("enabled", True))
        line = (
            int(float(line_cfg.get("x1", 0.1)) * width),
            int(float(line_cfg.get("y1", 0.72)) * height),
            int(float(line_cfg.get("x2", 0.9)) * width),
            int(float(line_cfg.get("y2", 0.72)) * height),
        )
        if line_enabled:
            cv2.line(annotated, line[:2], line[2:], (0, 220, 255), 3)

        results = self.model.track(
            frame,
            persist=True,
            conf=float(self.cfg.get("confidence", 0.35)),
            imgsz=int(self.cfg.get("image_size", 640)),
            verbose=False,
            tracker="bytetrack.yaml",
        )
        tracked = []
        boxes = results[0].boxes if results else None
        names = (results[0].names if results else None) or self.class_names
        if boxes is not None:
            for box in boxes:
                name = class_name(names, int(box.cls[0].item()))
                if name not in self.allowed_names and name != "person":
                    continue
                track_id = self._track_id(box)
                if track_id is None:
                    continue
                coords = tuple(float(v) for v in box.xyxy[0].tolist())
                tracked.append({
                    "name": name,
                    "track_id": track_id,
                    "confidence": float(box.conf[0].item()),
                    "box": coords,
                })

        events = []
        for det in tracked:
            self.last_seen[det["track_id"]] = frame_no
            if det["name"] not in self.allowed_names:
                continue
            events.extend(self._motion_events(det, frame.shape, line, line_enabled))
        helmet_events, display = self._helmet_events(frame, tracked, frame_no)
        events.extend(helmet_events)
        self._prune_tracks(frame_no)
        annotated = self._draw(annotated, tracked, events, display, frame_no)
        for event in events:
            self._record(annotated, frame_no, event)
        return annotated
