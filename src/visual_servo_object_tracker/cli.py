from __future__ import annotations

import argparse

from .controller import TargetSelector, VisualServoController
from .detector import YoloDetector
from .pipeline import TrackingPipeline, build_publishers
from .tracker import IouTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track an object and emit visual-servo movement commands."
    )
    parser.add_argument("--source", required=True, help="Image, video, or webcam index.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path/name.")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", default=None, help="cpu, 0, cuda:0, or empty auto.")
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated labels to keep before tracking.",
    )
    parser.add_argument(
        "--target-label",
        default=None,
        help="Preferred label to track, such as bottle or cell phone.",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--max-missed-frames", type=int, default=10)
    parser.add_argument(
        "--min-hits",
        type=int,
        default=1,
        help="Track must be seen this many times before it can be selected.",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=0.8,
        help="Proportional gain for movement command magnitude.",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.06,
        help="Normalized center area where the command becomes HOLD.",
    )
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--output", default="runs/tracking.jsonl")
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = YoloDetector(
        model_name=args.model,
        confidence=args.confidence,
        image_size=args.img_size,
        device=args.device,
        class_names=_parse_csv(args.classes),
    )
    tracker = IouTracker(
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed_frames,
    )
    selector = TargetSelector(target_label=args.target_label, min_hits=args.min_hits)
    controller = VisualServoController(gain=args.gain, deadband=args.deadband)
    publishers = build_publishers(args.output or None, args.serial_port)

    if not publishers:
        print("No publisher enabled; tracking will only be shown if --show is set.")

    pipeline = TrackingPipeline(
        detector=detector,
        tracker=tracker,
        selector=selector,
        controller=controller,
        publishers=publishers,
        show=args.show,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        frame_skip=args.frame_skip,
    )
    frames = pipeline.run(args.source)
    print(f"Processed {frames} frame(s).")


def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    main()

