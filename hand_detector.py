"""Finds hands in images. No webcam or window code here, so other features can reuse it."""

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Pairs of point numbers to join with lines when drawing the skeleton.
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class Hand:
    side: str  # "Left" or "Right": the person's own hand
    score: float  # confidence in the side, 0 to 1
    # 21 (x, y, z) points. x and y run from 0 to 1 across the image; z is depth
    # relative to the wrist (smaller = closer to the camera).
    # 0 = wrist; fingertips: 4 thumb, 8 index, 12 middle, 16 ring, 20 little.
    points: list[tuple[float, float, float]]


class HandDetector:
    """Tracks hands across the frames of one video. Use it in a `with` block."""

    def __init__(self, max_hands=2, min_confidence=0.5):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Hand model not found: {MODEL_PATH} (see README.md)")
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )
        self._last_ms = -1

    def detect(self, frame_bgr) -> list[Hand]:
        """Return the hands in an OpenCV frame. The frame must not be mirrored,
        otherwise left and right come out swapped."""
        # MediaPipe requires every timestamp to be later than the one before.
        self._last_ms = max(self._last_ms + 1, time.monotonic_ns() // 1_000_000)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ms)
        return [
            Hand(side[0].category_name, side[0].score, [(p.x, p.y, p.z) for p in points])
            for side, points in zip(result.handedness, result.hand_landmarks)
        ]

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
