"""Finds hands in images. No webcam or window code here, so other features can reuse it."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Pairs of point numbers to join with lines when drawing the skeleton.
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

# Searching the picture for a second hand takes about as long as following the first,
# so it isn't done on every frame.
FRAMES_BETWEEN_SEARCHES = 15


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

    def __init__(self, max_hands: Literal[1, 2] = 2, min_confidence=0.5):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Hand model not found: {MODEL_PATH} (see README.md)")
        self._single = _create_landmarker(1, min_confidence)
        self._pair = _create_landmarker(2, min_confidence) if max_hands == 2 else None
        self._following = False
        self._following_both = False
        self._frames_without_second = 0
        self._frames_without_hand = 0
        self._last_ms = -1

    def detect(self, frame_bgr) -> list[Hand]:
        """Return the hands in an OpenCV frame. The frame must not be mirrored,
        otherwise left and right come out swapped."""
        # MediaPipe requires every timestamp to be later than the one before.
        self._last_ms = max(self._last_ms + 1, time.monotonic_ns() // 1_000_000)
        # The model finds a new hand more often in a smoothly shrunk picture, but some
        # only in the full one, so take turns. Following a hand needs the full detail.
        if self._frames_without_hand % 2 == 0:
            small = cv2.resize(frame_bgr, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
            search_image = _to_image(small)
        else:
            search_image = _to_image(frame_bgr)
        result = self._follow(_to_image(frame_bgr) if self._following else search_image, search_image)
        self._following = bool(result.hand_landmarks)
        self._frames_without_hand = 0 if self._following else self._frames_without_hand + 1
        return [
            Hand(side[0].category_name, side[0].score, [(p.x, p.y, p.z) for p in points])
            for side, points in zip(result.handedness, result.hand_landmarks)
        ]

    def _follow(self, image, search_image):
        """Follow both hands while both are visible. Otherwise follow one, which is
        about twice as fast, and look for a second one now and then."""
        if not self._following_both:
            result = self._single.detect_for_video(image, self._last_ms)
            search = self._pair and self._frames_without_second % FRAMES_BETWEEN_SEARCHES == 0
            self._frames_without_second += 1
            if not (search and result.hand_landmarks):
                return result

        both = self._pair.detect_for_video(
            image if self._following_both else search_image, self._last_ms
        )
        if len(both.hand_landmarks) == 2:
            self._following_both = True
            self._frames_without_second = 0
        elif self._following_both:
            self._frames_without_second += 1
            self._following_both = self._frames_without_second < FRAMES_BETWEEN_SEARCHES
        else:
            # Keep the first result: a hand that was just found again is less exact
            # than one being followed, which would put a kink in a drawing.
            return result
        return both

    def close(self):
        self._single.close()
        if self._pair:
            self._pair.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class HalvesDetector:
    """Finds one hand in each half of the picture. In a whole wide picture the model
    misses some hands, depending on where they are; in the halves it finds them."""

    def __init__(self):
        self._detectors = [HandDetector(max_hands=1) for _ in range(2)]
        self._threads = ThreadPoolExecutor(2)

    def detect(self, frame_bgr) -> list[Hand]:
        """Return the hands in an OpenCV frame that isn't mirrored."""
        middle = frame_bgr.shape[1] // 2
        halves = [np.ascontiguousarray(half) for half in (frame_bgr[:, :middle], frame_bgr[:, middle:])]
        found = self._threads.map(lambda detector, half: detector.detect(half), self._detectors, halves)
        return [
            Hand(hand.side, hand.score, [((x + half) / 2, y, z / 2) for x, y, z in hand.points])
            for half, hands in enumerate(found)
            for hand in hands
        ]

    def close(self):
        self._threads.shutdown()
        for detector in self._detectors:
            detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _to_image(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _create_landmarker(hands, min_confidence):
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
    )
