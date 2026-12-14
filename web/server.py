"""Local website for Sentinel AI.

Run from the project folder:

    .venv/bin/python -m web.server
"""

from __future__ import annotations

import csv
import os
import socket
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from sentinel.monitor import SentinelMonitor, load_config
from sentinel.video_io import frames_per_second, open_writer

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 800 * 1024 * 1024
RULES = ("stop_line_crossing", "possible_wrong_way", "no_helmet")
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}

app = FastAPI(title="Sentinel AI")
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_float(value: str, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_preview(frame, path: Path) -> None:
    height, width = frame.shape[:2]
    image = frame
    if width > 960:
        scale = 960 / width
        image = cv2.resize(frame, (960, max(1, int(height * scale))))
    temporary = path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(temporary), image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    temporary.replace(path)


def _job_snapshot(job: dict) -> dict:
    return {
        "id": job["id"],
        "status": job["status"],
        "frame": job["frame"],
        "total": job["total"],
        "events": job["events"],
        "message": job["message"],
        "warnings": list(job["warnings"]),
        "rule_counts": dict(job["rule_counts"]),
        "rows": list(job["rows"]),
        "error": job["error"],
        "preview": job["preview_ready"],
    }


def _analyze(job: dict, video_path: str, overrides: dict) -> None:
    cap = None
    writer = None
    try:
        job["status"] = "running"
        job["message"] = "Loading detection models"
        monitor = SentinelMonitor(overrides=overrides)
        job["warnings"] = list(monitor.warnings)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            job["status"] = "error"
            job["error"] = "Could not open that video. Export it as an H.264 MP4 and try again."
            job["message"] = "Could not open the video"
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = frames_per_second(cap.get(cv2.CAP_PROP_FPS))
        output_video = monitor.output_dir / "annotated_video.mp4"
        preview_path = monitor.output_dir / "preview.jpg"
        job["total"] = total
        job["output_dir"] = str(monitor.output_dir)
        job["video_path"] = str(output_video)
        job["csv_path"] = str(monitor.csv_path)
        job["preview_path"] = str(preview_path)
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            annotated = monitor.process_frame(frame, frame_no)
            if writer is None:
                height, width = annotated.shape[:2]
                writer = open_writer(output_video, fps, (width, height))
            writer.write(annotated)
            job["frame"] = frame_no
            job["events"] = monitor.event_count
            job["message"] = f"Processed {frame_no} frames"
            if frame_no == 1 or frame_no % 8 == 0:
                _write_preview(annotated, preview_path)
                job["preview_ready"] = True
        if writer is not None:
            writer.release()
            writer = None
        job["rule_counts"] = {rule: int(monitor.rule_counts[rule]) for rule in RULES}
        job["rows"] = _read_csv(monitor.csv_path)
        job["events"] = monitor.event_count
        job["status"] = "done"
        job["message"] = "Analysis complete"
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["message"] = "Analysis stopped"
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        Path(video_path).unlink(missing_ok=True)


def _require_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That analysis was not found.")
    return job


@app.get("/api/config")
def api_config():
    config = load_config()
    stop = config.get("stop_line") or {}
    wrong = config.get("wrong_way") or {}
    helmet = config.get("helmet") or {}
    return {
        "confidence": float(config.get("confidence", 0.35)),
        "stop_enabled": bool(stop.get("enabled", True)),
        "x1": float(stop.get("x1", 0.10)),
        "y1": float(stop.get("y1", 0.72)),
        "x2": float(stop.get("x2", 0.90)),
        "y2": float(stop.get("y2", 0.72)),
        "wrong_enabled": bool(wrong.get("enabled", False)),
        "helmet_enabled": bool(helmet.get("enabled", True)),
        "require_two_wheeler": bool(helmet.get("require_two_wheeler", False)),
    }


@app.post("/api/analyze")
async def api_analyze(
    video: UploadFile = File(...),
    confidence: str = Form("0.35"),
    stop_enabled: str = Form("true"),
    x1: str = Form("0.10"),
    y1: str = Form("0.72"),
    x2: str = Form("0.90"),
    y2: str = Form("0.72"),
    wrong_enabled: str = Form("false"),
    helmet_enabled: str = Form("true"),
    require_two_wheeler: str = Form("false"),
):
    with jobs_lock:
        if any(job["status"] in {"queued", "running"} for job in jobs.values()):
            raise HTTPException(status_code=409, detail="An analysis is already running.")
    suffix = Path(video.filename or "clip.mp4").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Use an MP4, MOV, AVI, or MKV file.")

    temporary = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    size = 0
    try:
        while True:
            chunk = await video.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(status_code=413, detail="That video is larger than 800 MB.")
            temporary.write(chunk)
    except Exception:
        temporary.close()
        Path(temporary.name).unlink(missing_ok=True)
        raise
    temporary.close()
    if size == 0:
        Path(temporary.name).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="That file is empty.")

    job_id = uuid.uuid4().hex
    job = {
        "id": job_id,
        "status": "queued",
        "frame": 0,
        "total": 0,
        "events": 0,
        "message": "Queued",
        "warnings": [],
        "rule_counts": {rule: 0 for rule in RULES},
        "rows": [],
        "error": None,
        "preview_ready": False,
        "preview_path": "",
        "output_dir": "",
        "video_path": "",
        "csv_path": "",
    }
    overrides = {
        "confidence": _as_float(confidence, 0.35, 0.1, 0.9),
        "stop_line": {
            "enabled": _as_bool(stop_enabled),
            "x1": _as_float(x1, 0.10, 0.0, 1.0),
            "y1": _as_float(y1, 0.72, 0.0, 1.0),
            "x2": _as_float(x2, 0.90, 0.0, 1.0),
            "y2": _as_float(y2, 0.72, 0.0, 1.0),
        },
        "wrong_way": {"enabled": _as_bool(wrong_enabled)},
        "helmet": {
            "enabled": _as_bool(helmet_enabled),
            "require_two_wheeler": _as_bool(require_two_wheeler),
        },
    }
    with jobs_lock:
        jobs[job_id] = job
    threading.Thread(
        target=_analyze, args=(job, temporary.name, overrides), daemon=True
    ).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    return _job_snapshot(_require_job(job_id))


@app.get("/api/jobs/{job_id}/preview.jpg")
def api_preview(job_id: str):
    job = _require_job(job_id)
    path = Path(job.get("preview_path") or "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No preview yet.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/video")
def api_video(job_id: str):
    job = _require_job(job_id)
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail="The video is still being written.")
    path = Path(job.get("video_path") or "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated video was not created.")
    return FileResponse(path, media_type="video/mp4", filename="sentinel_annotated.mp4")


@app.get("/api/jobs/{job_id}/events.csv")
def api_csv(job_id: str):
    job = _require_job(job_id)
    path = Path(job.get("csv_path") or "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Event log was not created.")
    return FileResponse(path, media_type="text/csv", filename="sentinel_violations.csv")


@app.get("/api/jobs/{job_id}/evidence/{name}")
def api_evidence(job_id: str, name: str):
    if name != Path(name).name or not name.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="Unknown evidence file.")
    job = _require_job(job_id)
    root = Path(job.get("output_dir") or "")
    path = root / "evidence" / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Evidence image was not found.")
    return FileResponse(path, media_type="image/jpeg")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def main():
    host, port = "127.0.0.1", 8765
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        if probe.connect_ex((host, port)) == 0:
            print(f"Sentinel is already running at http://{host}:{port}")
            print("Open that address in your browser.")
            return
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
