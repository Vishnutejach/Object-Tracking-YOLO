from __future__ import annotations

from .types import Detection, Track


class IouTracker:
    """Small object tracker that associates detections with tracks using IoU."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 10):
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_track_id = 1
        self._tracks: list[Track] = []

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def update(self, detections: list[Detection]) -> list[Track]:
        matches: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(self._tracks)))
        unmatched_detections = set(range(len(detections)))

        scored_pairs = []
        for track_index, track in enumerate(self._tracks):
            for detection_index, detection in enumerate(detections):
                if track.label != detection.label:
                    continue
                score = iou(track.bbox_xyxy, detection.bbox_xyxy)
                if score >= self.iou_threshold:
                    scored_pairs.append((score, track_index, detection_index))

        for _, track_index, detection_index in sorted(scored_pairs, reverse=True):
            if track_index not in unmatched_tracks:
                continue
            if detection_index not in unmatched_detections:
                continue
            matches.append((track_index, detection_index))
            unmatched_tracks.remove(track_index)
            unmatched_detections.remove(detection_index)

        for track_index, detection_index in matches:
            self._tracks[track_index].update(detections[detection_index])

        for track_index in unmatched_tracks:
            self._tracks[track_index].mark_missed()

        for detection_index in unmatched_detections:
            self._tracks.append(self._new_track(detections[detection_index]))

        self._tracks = [
            track
            for track in self._tracks
            if track.missed_frames <= self.max_missed_frames
        ]
        return self.tracks

    def _new_track(self, detection: Detection) -> Track:
        track = Track(
            track_id=self._next_track_id,
            label=detection.label,
            confidence=detection.confidence,
            bbox_xyxy=detection.bbox_xyxy,
        )
        self._next_track_id += 1
        return track


def iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union

