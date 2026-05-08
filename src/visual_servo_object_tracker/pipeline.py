from __future__ import annotations

from pathlib import Path
from typing import Any

from .controller import TargetSelector, VisualServoController
from .detector import YoloDetector
from .publishers import JsonLinePublisher, Publisher, SerialPublisher
from .tracker import IouTracker
from .types import Track


class TrackingPipeline:
    def __init__(
        self,
        detector: YoloDetector,
        tracker: IouTracker,
        selector: TargetSelector,
        controller: VisualServoController,
        publishers: list[Publisher],
        show: bool = False,
        camera_width: int | None = None,
        camera_height: int | None = None,
        frame_skip: int = 1,
    ):
        self.detector = detector
        self.tracker = tracker
        self.selector = selector
        self.controller = controller
        self.publishers = publishers
        self.show = show
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.frame_skip = max(1, frame_skip)

    def run(self, source: str) -> int:
        cv2 = _load_cv2()
        source_value: int | str = int(source) if source.isdigit() else source
        capture = None

        try:
            if isinstance(source_value, str) and Path(source_value).is_file():
                image = cv2.imread(source_value)
                if image is None:
                    raise RuntimeError(f"Unable to read image: {source}")
                self._process_frame(cv2, image, frame_id=0)
                if self.show:
                    cv2.imshow("Visual Servo Object Tracker", image)
                    cv2.waitKey(0)
                return 1

            capture = cv2.VideoCapture(source_value)
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open source: {source}")

            if self.camera_width:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            if self.camera_height:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)

            frame_id = 0
            last_tracks: list[Track] = []
            last_target = None
            last_command = None

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if frame_id % self.frame_skip == 0:
                    last_tracks, last_target, last_command = self._process_frame(
                        cv2, frame, frame_id
                    )
                elif self.show:
                    _draw_overlay(cv2, frame, last_tracks, last_target, last_command)

                if self.show:
                    cv2.imshow("Visual Servo Object Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_id += 1

            return frame_id
        finally:
            if capture is not None:
                capture.release()
            if self.show:
                cv2.destroyAllWindows()
            for publisher in self.publishers:
                publisher.close()

    def _process_frame(self, cv2, frame, frame_id: int):
        height, width = frame.shape[:2]
        detections = self.detector.detect(frame)
        tracks = self.tracker.update(detections)
        target = self.selector.select(tracks)
        command = self.controller.command_for(target, width, height)

        payload: dict[str, Any] = {
            "frame_id": frame_id,
            "tracks": [track.to_dict() for track in tracks],
            "target": _target_payload(target, command),
            "command": command.to_dict(),
        }
        for publisher in self.publishers:
            publisher.publish(payload)

        if self.show:
            _draw_overlay(cv2, frame, tracks, target, command)

        return tracks, target, command


def build_publishers(output: str | None, serial_port: str | None) -> list[Publisher]:
    publishers: list[Publisher] = []
    if output:
        publishers.append(JsonLinePublisher(output))
    if serial_port:
        publishers.append(SerialPublisher(serial_port))
    return publishers


def _target_payload(target, command) -> dict[str, Any] | None:
    if target is None:
        return None
    payload = target.to_dict()
    payload["error_xy_normalized"] = [
        round(command.error_xy_normalized[0], 4),
        round(command.error_xy_normalized[1], 4),
    ]
    return payload


def _load_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python to run the tracking pipeline.") from exc
    return cv2


def _draw_overlay(cv2, frame, tracks, target, command) -> None:
    height, width = frame.shape[:2]
    center = (width // 2, height // 2)
    cv2.line(frame, (center[0] - 20, center[1]), (center[0] + 20, center[1]), (255, 255, 255), 1)
    cv2.line(frame, (center[0], center[1] - 20), (center[0], center[1] + 20), (255, 255, 255), 1)

    target_id = target.track_id if target else None
    for track in tracks:
        x1, y1, x2, y2 = [int(value) for value in track.bbox_xyxy]
        is_target = track.track_id == target_id
        color = (40, 220, 90) if is_target else (80, 160, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"#{track.track_id} {track.label} {track.confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if target is not None and command is not None:
        tx, ty = [int(value) for value in target.center_xy]
        cv2.circle(frame, (tx, ty), 5, (0, 255, 255), -1)
        cv2.arrowedLine(frame, center, (tx, ty), (0, 255, 255), 2)

    status = command.action if command is not None else "SEARCH"
    cv2.putText(
        frame,
        status,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

