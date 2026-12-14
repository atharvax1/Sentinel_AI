import argparse

import cv2

from sentinel.monitor import SentinelMonitor
from sentinel.video_io import frames_per_second, open_writer


def main():
    parser = argparse.ArgumentParser(description="Sentinel AI traffic monitoring")
    parser.add_argument("--source", required=True, help="Video path or webcam index (0)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    monitor = SentinelMonitor(args.config)
    for warning in monitor.warnings:
        print(f"Warning: {warning}")
    fps = frames_per_second(cap.get(cv2.CAP_PROP_FPS))
    is_camera = isinstance(source, int)
    writer = None
    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            annotated = monitor.process_frame(frame, frame_no)
            if writer is None and not is_camera:
                height, width = annotated.shape[:2]
                writer = open_writer(monitor.output_dir / "annotated_video.mp4", fps, (width, height))
            if writer is not None:
                writer.write(annotated)
            cv2.imshow("Sentinel AI — press q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Finished. Events logged: {monitor.event_count}")
    for rule, count in sorted(monitor.rule_counts.items()):
        print(f"  {rule}: {count}")
    print(f"Output: {monitor.output_dir.resolve()}")


if __name__ == "__main__":
    main()
