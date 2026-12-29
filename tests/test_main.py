"""Tests the webcam window with a fake camera and screen. Your webcam stays off."""

import sys

import cv2
import numpy as np
import pytest

import main
from hand_detector import Hand

NO_KEY = -1
ESC = 27


class FakeCamera:
    def __init__(self, frames=1000, opened=True):
        self.frames = frames
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.frames == 0:
            return False, None
        self.frames -= 1
        return True, np.zeros((200, 400, 3), np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, hands=()):
        self.hands = list(hands)

    def detect(self, frame):
        return self.hands


class FakeScreen:
    """Stands in for OpenCV's window and keyboard."""

    def __init__(self):
        self.shown = []
        self.keys = []  # one per frame; no key once they run out
        self.closed_after = None  # number of frames until the X is clicked

    def imshow(self, _window, frame):
        self.shown.append(frame)
        assert len(self.shown) < 50, "the app did not stop"

    def wait_key(self, _delay):
        return self.keys.pop(0) if self.keys else NO_KEY

    def get_window_property(self, *_):
        closed = self.closed_after is not None and len(self.shown) >= self.closed_after
        return 0.0 if closed else 1.0


@pytest.fixture
def screen(monkeypatch):
    fake = FakeScreen()
    monkeypatch.setattr(cv2, "imshow", fake.imshow)
    monkeypatch.setattr(cv2, "waitKey", fake.wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", fake.get_window_property)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return fake


def hand_at(x, y, side="Left"):
    return Hand(side, 0.9, [(x, y, 0.0)] * 21)


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_draw_hand_uses_mirrored_position_and_side_color(side):
    frame = np.zeros((200, 400, 3), np.uint8)
    main.draw_hand(frame, hand_at(0.25, 0.9, side))

    # 0.25 across the camera image is 0.75 across the mirrored one.
    assert tuple(frame[180, 300]) == main.WHITE
    assert not frame[165:, :200].any()
    label = frame[:170].reshape(-1, 3)
    assert (label == main.COLORS[side]).all(axis=1).any()


def test_draw_hand_partly_outside_the_image():
    frame = np.zeros((200, 400, 3), np.uint8)
    main.draw_hand(frame, hand_at(1.2, -0.3))


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), ESC])
def test_quit_keys_stop_the_app(screen, key):
    screen.keys = [NO_KEY, ord("x"), key]
    main.run(FakeCamera(), FakeDetector())
    assert len(screen.shown) == 3


def test_closing_the_window_stops_the_app(screen):
    screen.closed_after = 2
    main.run(FakeCamera(), FakeDetector())
    assert len(screen.shown) == 2


def test_detected_hands_are_shown(screen):
    screen.keys = [ord("q")]
    main.run(FakeCamera(), FakeDetector([hand_at(0.25, 0.9)]))
    assert tuple(screen.shown[0][180, 300]) == main.WHITE


def test_camera_that_stops_is_reported(screen):
    with pytest.raises(SystemExit, match="stopped sending"):
        main.run(FakeCamera(frames=2), FakeDetector())
    assert len(screen.shown) == 2


@pytest.mark.parametrize("arguments, number", [([], 0), (["--camera", "1"], 1)])
def test_main_opens_the_chosen_camera_and_releases_it(screen, monkeypatch, arguments, number):
    camera = FakeCamera()
    opened = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, _backend: opened.append(index) or camera)
    monkeypatch.setattr(sys, "argv", ["main.py", *arguments])
    screen.keys = [ord("q")]

    main.main()

    assert opened == [number]
    assert camera.released


def test_unavailable_camera_is_explained(screen, monkeypatch):
    camera = FakeCamera(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: camera)
    monkeypatch.setattr(sys, "argv", ["main.py"])

    with pytest.raises(SystemExit, match="Could not open camera 0"):
        main.main()
    assert camera.released
