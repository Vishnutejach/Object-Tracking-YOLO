from __future__ import annotations

from typing import Iterable

from .types import Detection


class YoloDetector:
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence: float = 0.35,
        image_size: int = 640,
        device: str | None = None,
        class_names: Iterable[str] | None = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Install ultralytics to use YOLO detection: pip install ultralytics"
            ) from exc

        self.model = YOLO(model_name)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.class_names = {name.lower() for name in class_names or []}

    def detect(self, frame) -> list[Detection]:
        if self.device not in (None, "", "cpu"):
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "GPU inference was requested, but PyTorch is not installed."
                ) from exc
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "GPU inference was requested with --device, but this Python "
                    "environment has CPU-only PyTorch. Reinstall PyTorch with CUDA "
                    "support, or run with --device cpu."
                )

        results = self.model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = str(names.get(class_id, class_id))
                if self.class_names and label.lower() not in self.class_names:
                    continue
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(box.conf[0]),
                        bbox_xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),
                    )
                )
        return detections

