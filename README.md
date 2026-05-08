# Visual Servo Object Tracker

Real-time object detection and tracking with visual-servo command generation. The project detects objects in a camera feed, maintains stable track IDs across frames, selects a target, and converts the target's position error into simple movement commands.

The output can be used by a downstream controller, robot script, camera gimbal, or monitoring system that needs more than bounding boxes.

## Features

- YOLO-based object detection with webcam, image, video, HTTP stream, or RTSP input.
- Lightweight IoU tracking for stable object IDs across frames.
- Target selection by class label, confidence, and track stability.
- Visual-servo commands: `MOVE_LEFT`, `MOVE_RIGHT`, `MOVE_UP`, `MOVE_DOWN`, `HOLD`, and `SEARCH`.
- JSONL logging for integration with external systems.
- Optional serial output for microcontroller or robot-controller experiments.
- CPU and CUDA GPU execution support.

## Robotics Use Cases

- **Camera-guided alignment:** keep a target object centered before inspection, grasping, or tool positioning.
- **Pre-grasp positioning:** estimate whether a target is left, right, above, or below the camera center before a pick attempt.
- **Pan-tilt camera control:** send high-level movement commands to keep a selected object in view.
- **Mobile robot approach:** use target offset as a simple perception signal for object-facing alignment.
- **Workcell monitoring:** track objects entering or leaving a region and log state changes for automation.
- **Human-in-the-loop robotics demos:** show how perception data can be converted into controller-friendly commands without requiring a physical robot arm.

## How It Works

```text
camera frame
  -> YOLO detector
  -> IoU tracker
  -> target selector
  -> visual-servo controller
  -> overlay + JSON/serial command output
```

## Installation

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

For NVIDIA GPU inference, install a CUDA-enabled PyTorch build before installing the project:

```powershell
py -3.10 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Usage

Track the best visible object:

```powershell
python -m visual_servo_object_tracker --source 0 --show --model yolo11s.pt --output ""
```

Track a specific class:

```powershell
python -m visual_servo_object_tracker --source 0 --show --model yolo11m.pt --target-label bottle --output ""
```

Run on GPU:

```powershell
python -m visual_servo_object_tracker --source 0 --show --model yolo11m.pt --device 0 --output ""
```

Use a phone/IP camera stream:

```powershell
python -m visual_servo_object_tracker --source "http://192.168.137.93:8080/video" --show --model yolo11s.pt --img-size 320 --device 0 --frame-skip 4 --output ""
```

Filter classes before tracking:

```powershell
python -m visual_servo_object_tracker --source 0 --show --classes bottle,cup,cell phone,laptop --output ""
```

## Output

Each JSONL record contains the active tracks, selected target, and visual-servo command:

```json
{
  "frame_id": 42,
  "target": {
    "track_id": 3,
    "label": "bottle",
    "confidence": 0.88,
    "center_xy": [402.5, 219.0],
    "error_xy_normalized": [0.258, -0.088]
  },
  "command": {
    "action": "MOVE_RIGHT_UP",
    "vx": 0.206,
    "vy": -0.07,
    "is_aligned": false
  }
}
```

## Tuning

- Use `--model yolo11s.pt` for speed and `--model yolo11m.pt` or `yolo11l.pt` for better accuracy.
- Use `--img-size 320` or `416` for faster webcam/phone streams.
- Use `--frame-skip 2` or `4` to reduce inference load on live streams.
- Increase `--deadband` if the controller switches direction too often near the center.
- Increase `--min-hits` if target selection flickers between objects.

## Tests

```powershell
python -m unittest discover -s tests
```
