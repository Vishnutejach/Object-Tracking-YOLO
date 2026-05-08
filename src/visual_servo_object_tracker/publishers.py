from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol


class Publisher(Protocol):
    def publish(self, payload: dict[str, Any]) -> None:
        ...

    def close(self) -> None:
        ...


class JsonLinePublisher:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")

    def publish(self, payload: dict[str, Any]) -> None:
        self._file.write(json.dumps(payload, sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class SerialPublisher:
    def __init__(self, port: str, baudrate: int = 115200):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("Install pyserial to use serial publishing.") from exc

        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=1)

    def publish(self, payload: dict[str, Any]) -> None:
        command = payload.get("command", payload)
        self._serial.write(json.dumps(command, sort_keys=True).encode("utf-8") + b"\n")

    def close(self) -> None:
        self._serial.close()

