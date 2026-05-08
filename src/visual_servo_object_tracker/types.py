from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(float(value), 2) for value in self.bbox_xyxy],
            "center_xy": [round(float(value), 2) for value in self.center_xy],
        }


@dataclass
class Track:
    track_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    age: int = 1
    missed_frames: int = 0
    hits: int = 1

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def update(self, detection: Detection) -> None:
        self.label = detection.label
        self.confidence = detection.confidence
        self.bbox_xyxy = detection.bbox_xyxy
        self.age += 1
        self.hits += 1
        self.missed_frames = 0

    def mark_missed(self) -> None:
        self.age += 1
        self.missed_frames += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(float(value), 2) for value in self.bbox_xyxy],
            "center_xy": [round(float(value), 2) for value in self.center_xy],
            "age": self.age,
            "missed_frames": self.missed_frames,
            "hits": self.hits,
        }

