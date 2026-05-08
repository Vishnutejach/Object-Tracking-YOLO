import unittest

from visual_servo_object_tracker.controller import (
    TargetSelector,
    VisualServoController,
)
from visual_servo_object_tracker.types import Track


class VisualServoControllerTests(unittest.TestCase):
    def test_hold_when_target_is_centered(self):
        controller = VisualServoController(gain=1.0, deadband=0.1)
        track = Track(1, "bottle", 0.9, (90, 90, 110, 110))

        command = controller.command_for(track, frame_width=200, frame_height=200)

        self.assertEqual(command.action, "HOLD")
        self.assertTrue(command.is_aligned)
        self.assertEqual(command.vx, 0.0)
        self.assertEqual(command.vy, 0.0)

    def test_generates_directional_command(self):
        controller = VisualServoController(gain=1.0, deadband=0.05)
        track = Track(1, "bottle", 0.9, (140, 20, 180, 60))

        command = controller.command_for(track, frame_width=200, frame_height=200)

        self.assertEqual(command.action, "MOVE_RIGHT_UP")
        self.assertGreater(command.vx, 0.0)
        self.assertLess(command.vy, 0.0)

    def test_search_when_no_target(self):
        controller = VisualServoController()

        command = controller.command_for(None, frame_width=200, frame_height=200)

        self.assertEqual(command.action, "SEARCH")
        self.assertFalse(command.is_aligned)


class TargetSelectorTests(unittest.TestCase):
    def test_prefers_requested_label(self):
        selector = TargetSelector(target_label="cup")
        tracks = [
            Track(1, "bottle", 0.99, (0, 0, 100, 100)),
            Track(2, "cup", 0.7, (10, 10, 40, 40)),
        ]

        target = selector.select(tracks)

        self.assertEqual(target.track_id, 2)


if __name__ == "__main__":
    unittest.main()

