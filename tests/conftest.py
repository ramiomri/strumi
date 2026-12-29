"""A fake camera, detector and screen, so tests never turn on your webcam."""

import cv2
import numpy as np
import pytest

from hand_detector import Hand

NO_KEY = -1
ESC = 27


class FakeCamera:
    def __init__(self, frames=1000, opened=True):
        self.frames = frames
        self.opened = opened
        self.released = False
        self.settings = {}  # in the order they were set

    def set(self, setting, value):
        self.settings.pop(setting, None)
        self.settings[setting] = value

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
    monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return fake


def hand_at(x, y, side="Left"):
    return Hand(side, 0.9, [(x, y, 0.0)] * 21)
