import unittest

from visual_servo_object_tracker.tracker import IouTracker, iou
from visual_servo_object_tracker.types import Detection


class IouTests(unittest.TestCase):
    def test_iou_for_overlapping_boxes(self):
        score = iou((0, 0, 100, 100), (50, 50, 150, 150))

        self.assertAlmostEqual(score, 2500 / 17500)


class IouTrackerTests(unittest.TestCase):
    def test_keeps_track_id_for_matching_detection(self):
        tracker = IouTracker(iou_threshold=0.2)

        first = tracker.update([Detection("bottle", 0.9, (0, 0, 100, 100))])
        second = tracker.update([Detection("bottle", 0.8, (5, 5, 105, 105))])

        self.assertEqual(first[0].track_id, second[0].track_id)
        self.assertEqual(second[0].hits, 2)

    def test_creates_new_track_for_different_label(self):
        tracker = IouTracker(iou_threshold=0.2)

        tracker.update([Detection("bottle", 0.9, (0, 0, 100, 100))])
        tracks = tracker.update([Detection("cup", 0.8, (5, 5, 105, 105))])

        self.assertEqual(len(tracks), 2)


if __name__ == "__main__":
    unittest.main()
