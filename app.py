import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from sentinel.monitor import SentinelMonitor, load_config
from sentinel.video_io import frames_per_second, open_writer

RULE_LABELS = {
    "stop_line_crossing": "Stop-line crossings",
    "possible_wrong_way": "Wrong-way candidates",
    "no_helmet": "No-helmet candidates",
}


st.set_page_config(page_title="Sentinel AI", page_icon="🚦", layout="wide")
st.title("🚦 Sentinel AI")
st.caption("Traffic-video assistant. Every flag is a candidate for a person to review.")

cfg = load_config()
stop = cfg.get("stop_line") or {}
wrong = cfg.get("wrong_way") or {}
helmet_cfg = cfg.get("helmet") or {}

with st.sidebar:
    st.header("Monitoring settings")
    confidence = st.slider(
        "Vehicle confidence", 0.10, 0.90, float(cfg.get("confidence", 0.35)), 0.05
    )
    stop_enabled = st.toggle("Stop-line check", value=bool(stop.get("enabled", True)))
    x1 = st.slider("Line start x", 0.0, 1.0, float(stop.get("x1", 0.10)), 0.01)
    y1 = st.slider("Line start y", 0.0, 1.0, float(stop.get("y1", 0.72)), 0.01)
    x2 = st.slider("Line end x", 0.0, 1.0, float(stop.get("x2", 0.90)), 0.01)
    y2 = st.slider("Line end y", 0.0, 1.0, float(stop.get("y2", 0.72)), 0.01)
    wrong_enabled = st.toggle("Wrong-way check", value=bool(wrong.get("enabled", False)))
    helmet_enabled = st.toggle("Helmet check", value=bool(helmet_cfg.get("enabled", True)))
    require_bike = st.toggle(
        "Only flag a missing helmet on a detected motorcycle or bicycle",
        value=bool(helmet_cfg.get("require_two_wheeler", False)),
    )
    st.info("The stop line is a candidate marker. It does not know if the signal was red.")
    st.caption("Coordinates are fractions of the frame. y grows downward.")

uploaded = st.file_uploader("Upload traffic video", type=["mp4", "mov", "avi", "mkv"])
run = st.button("Analyze video", type="primary", disabled=uploaded is None)


def _preview(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if width > 720:
        scale = 720 / width
        rgb = cv2.resize(rgb, (720, max(1, int(height * scale))))
    return rgb


def _show_run(result):
    counts = result["rule_counts"]
    st.success(f"Analysis complete. Candidate events: {result['event_count']}")
    for warning in result.get("warnings") or []:
        st.warning(warning)
    columns = st.columns(len(RULE_LABELS))
    for column, (rule, label) in zip(columns, RULE_LABELS.items()):
        column.metric(label, counts.get(rule, 0))
    csv_path = Path(result["csv_path"])
    if csv_path.exists():
        frame = pd.read_csv(csv_path)
        st.subheader("Candidate events")
        if frame.empty:
            st.write("No candidate events were logged.")
        else:
            st.dataframe(frame, width="stretch", hide_index=True)
        st.download_button(
            "Download events CSV",
            csv_path.read_bytes(),
            file_name="sentinel_violations.csv",
            mime="text/csv",
            key="download_events",
        )
    video_path = Path(result["video_path"])
    if video_path.exists() and video_path.stat().st_size > 0:
        st.video(str(video_path))
    st.caption(f"Evidence and output files saved in: {result['output_dir']}")


if run and uploaded:
    suffix = Path(uploaded.name).suffix or ".mp4"
    tmp_path = None
    cap = None
    writer = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name
        overrides = {
            "confidence": float(confidence),
            "stop_line": {"enabled": stop_enabled, "x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "wrong_way": {"enabled": wrong_enabled},
            "helmet": {"enabled": helmet_enabled, "require_two_wheeler": require_bike},
        }
        with st.spinner("Loading detection models…"):
            monitor = SentinelMonitor(overrides=overrides)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            st.error("Could not open that video. Export it as an H.264 MP4 and try again.")
            st.stop()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = frames_per_second(cap.get(cv2.CAP_PROP_FPS))
        progress = st.progress(0)
        status = st.empty()
        preview = st.empty()
        output_video = monitor.output_dir / "annotated_video.mp4"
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
            if frame_no == 1 or frame_no % 10 == 0:
                preview.image(_preview(annotated), caption=f"Processed frame {frame_no}")
                if total:
                    progress.progress(min(frame_no / total, 1.0))
                status.write(
                    f"Processed {frame_no} frames · candidate events: {monitor.event_count}"
                )
        if total:
            progress.progress(1.0)
        status.write(f"Processed {frame_no} frames · candidate events: {monitor.event_count}")
        st.session_state.last_run = {
            "event_count": monitor.event_count,
            "rule_counts": {rule: monitor.rule_counts[rule] for rule in RULE_LABELS},
            "csv_path": str(monitor.csv_path),
            "video_path": str(output_video),
            "output_dir": str(monitor.output_dir),
            "warnings": list(monitor.warnings),
        }
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

if st.session_state.get("last_run"):
    _show_run(st.session_state.last_run)
