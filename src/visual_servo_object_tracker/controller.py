from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .types import Track


@dataclass(frozen=True)
class ServoCommand:
    action: str
    vx: float
    vy: float
    error_xy_normalized: tuple[float, float]
    is_aligned: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "vx": round(self.vx, 4),
            "vy": round(self.vy, 4),
            "error_xy_normalized": [
                round(self.error_xy_normalized[0], 4),
                round(self.error_xy_normalized[1], 4),
            ],
            "is_aligned": self.is_aligned,
        }


class VisualServoController:
    """Converts target center error into proportional movement commands."""

    def __init__(self, gain: float = 0.8, deadband: float = 0.06):
        self.gain = gain
        self.deadband = deadband

    def command_for(
        self, track: Track | None, frame_width: int, frame_height: int
    ) -> ServoCommand:
        if track is None:
            return ServoCommand(
                action="SEARCH",
                vx=0.0,
                vy=0.0,
                error_xy_normalized=(0.0, 0.0),
                is_aligned=False,
            )

        center_x, center_y = track.center_xy
        error_x = (center_x - frame_width / 2.0) / max(frame_width / 2.0, 1.0)
        error_y = (center_y - frame_height / 2.0) / max(frame_height / 2.0, 1.0)
        vx = self._control_value(error_x)
        vy = self._control_value(error_y)

        is_aligned = vx == 0.0 and vy == 0.0
        return ServoCommand(
            action=self._action_name(vx, vy),
            vx=vx,
            vy=vy,
            error_xy_normalized=(error_x, error_y),
            is_aligned=is_aligned,
        )

    def _control_value(self, error: float) -> float:
        if abs(error) < self.deadband:
            return 0.0
        return max(-1.0, min(1.0, error * self.gain))

    @staticmethod
    def _action_name(vx: float, vy: float) -> str:
        if vx == 0.0 and vy == 0.0:
            return "HOLD"

        parts: list[str] = []
        if vx < 0:
            parts.append("LEFT")
        elif vx > 0:
            parts.append("RIGHT")

        if vy < 0:
            parts.append("UP")
        elif vy > 0:
            parts.append("DOWN")

        return "MOVE_" + "_".join(parts)


class TargetSelector:
    def __init__(self, target_label: str | None = None, min_hits: int = 1):
        self.target_label = target_label.lower() if target_label else None
        self.min_hits = min_hits

    def select(self, tracks: list[Track]) -> Track | None:
        candidates = [
            track
            for track in tracks
            if track.missed_frames == 0 and track.hits >= self.min_hits
        ]
        if self.target_label:
            candidates = [
                track
                for track in candidates
                if track.label.lower() == self.target_label
            ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item.confidence, item.hits, item.area))

