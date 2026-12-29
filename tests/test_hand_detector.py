"""Tests hand detection with the real model."""

import hashlib
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import hand_detector
from hand_detector import HalvesDetector, HandDetector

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


def test_second_hand_is_noticed_and_followed(photo):
    """With one hand visible, the detector only looks for a second one now and then."""
    one_hand = photo.copy()
    one_hand[len(photo) * 58 // 100 :] = 90  # cover the lower hand
    with HandDetector() as detector:
        wait = hand_detector.FRAMES_BETWEEN_SEARCHES
        assert [len(detector.detect(one_hand)) for _ in range(wait + 3)] == [1] * (wait + 3)
        assert [len(detector.detect(photo)) for _ in range(wait + 5)][wait:] == [2] * 5
        assert [len(detector.detect(one_hand)) for _ in range(wait + 3)] == [1] * (wait + 3)


def test_searching_for_a_second_hand_does_not_move_the_first(monkeypatch):
    """The search finds the first hand again, but slightly off, so it must be ignored."""

    class FakeLandmarker:
        def __init__(self, hands, _min_confidence):
            self.x = 0.5 if hands == 1 else 0.6

        def detect_for_video(self, _image, _timestamp):
            point = SimpleNamespace(x=self.x, y=0.5, z=0)
            side = SimpleNamespace(category_name="Left", score=0.9)
            return SimpleNamespace(handedness=[[side]], hand_landmarks=[[point] * 21])

        def close(self):
            pass

    monkeypatch.setattr(hand_detector, "_create_landmarker", FakeLandmarker)
    blank = np.zeros((480, 640, 3), np.uint8)
    with HandDetector() as detector:
        assert {detector.detect(blank)[0].points[8][0] for _ in range(40)} == {0.5}


def test_halves_find_a_hand_on_each_side_of_a_wide_picture(photo):
    hand = photo[290:470, 150:420]
    wide = np.full((720, 1280, 3), 60, np.uint8)
    wide[100:280, 60:330], wide[400:580, 900:1170] = hand, cv2.flip(hand, 1)
    with HalvesDetector() as detector:
        hands = detector.detect(wide)
    left, right = sorted((hand.points[9][:2] for hand in hands))
    assert 60 < left[0] * 1280 < 330 and 100 < left[1] * 720 < 280
    assert 900 < right[0] * 1280 < 1170 and 400 < right[1] * 720 < 580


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
