"""Tests hand detection with the real model."""

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

import hand_detector
from hand_detector import HandDetector

# Google's MediaPipe test photo: one person showing both hands. It is downloaded
# the first time the tests run, so the photo isn't published in this repository.
PHOTO_URL = "https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg"
PHOTO_SHA256 = "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12"
PHOTO_PATH = Path(__file__).parent / "data" / "woman_hands.jpg"


@pytest.fixture(scope="session")
def photo():
    if not PHOTO_PATH.exists():
        try:
            with urllib.request.urlopen(PHOTO_URL, timeout=20) as response:
                data = response.read()
        except OSError as error:
            pytest.skip(f"could not download the test photo: {error}")
        assert hashlib.sha256(data).hexdigest() == PHOTO_SHA256, "the test photo has changed"
        PHOTO_PATH.parent.mkdir(exist_ok=True)
        PHOTO_PATH.write_bytes(data)
    return cv2.imread(str(PHOTO_PATH))


def wrist_height(hands, side):
    """How far down the image a hand's wrist is, from 0 (top) to 1 (bottom)."""
    return next(hand.points[0][1] for hand in hands if hand.side == side)


def test_finds_both_hands(photo):
    with HandDetector() as detector:
        hands = detector.detect(photo)

    assert sorted(hand.side for hand in hands) == ["Left", "Right"]
    # The person's right hand is the raised one.
    assert wrist_height(hands, "Right") < wrist_height(hands, "Left")
    for hand in hands:
        assert len(hand.points) == 21
        assert 0.5 < hand.score <= 1


def test_mirrored_image_swaps_left_and_right(photo):
    """Why main.py must detect first and mirror afterwards."""
    with HandDetector() as detector:
        hands = detector.detect(cv2.flip(photo, 1))

    assert wrist_height(hands, "Left") < wrist_height(hands, "Right")


def test_max_hands_limits_the_result(photo):
    with HandDetector(max_hands=1) as detector:
        assert len(detector.detect(photo)) == 1


def test_no_hands_in_a_blank_image():
    with HandDetector() as detector:
        assert detector.detect(np.full((480, 640, 3), 127, np.uint8)) == []


def test_frames_in_the_same_millisecond(monkeypatch):
    """MediaPipe rejects a timestamp that is not later than the previous one."""
    monkeypatch.setattr(hand_detector.time, "monotonic_ns", lambda: 5_000_000)
    blank = np.zeros((480, 640, 3), np.uint8)
    with HandDetector() as detector:
        for _ in range(3):
            assert detector.detect(blank) == []


def test_missing_model_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(hand_detector, "MODEL_PATH", tmp_path / "missing.task")
    with pytest.raises(FileNotFoundError, match="README"):
        HandDetector()
