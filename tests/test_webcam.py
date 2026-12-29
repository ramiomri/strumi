"""Tests the webcam window with a fake camera and screen. Your webcam stays off."""

import sys

import cv2
import numpy as np
import pytest

import webcam
from conftest import ESC, NO_KEY, FakeCamera, FakeDetector, hand_at


class FakeApp:
    """Does nothing."""

    title = "test"
    help = ""

    def update(self, view, hands):
        pass

    def draw(self, view):
        pass

    def press(self, key):
        pass


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_draw_hand_uses_mirrored_position_and_side_color(side):
    frame = np.zeros((200, 400, 3), np.uint8)
    webcam.draw_hand(frame, hand_at(0.25, 0.9, side))

    # 0.25 across the camera image is 0.75 across the mirrored one.
    assert tuple(frame[180, 300]) == webcam.WHITE
    assert not frame[165:, :200].any()
    label = frame[:170].reshape(-1, 3)
    assert (label == webcam.COLORS[side]).all(axis=1).any()


def test_draw_hand_partly_outside_the_image():
    frame = np.zeros((200, 400, 3), np.uint8)
    webcam.draw_hand(frame, hand_at(1.2, -0.3))


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), ESC])
def test_quit_keys_stop_the_app(screen, key):
    screen.keys = [NO_KEY, ord("x"), key]
    webcam.run(FakeCamera(), FakeDetector(), FakeApp())
    assert len(screen.shown) == 3


def test_closing_the_window_stops_the_app(screen):
    screen.closed_after = 2
    webcam.run(FakeCamera(), FakeDetector(), FakeApp())
    assert len(screen.shown) == 2


def test_detected_hands_are_shown(screen):
    screen.keys = [ord("q")]
    webcam.run(FakeCamera(), FakeDetector([hand_at(0.25, 0.9)]), FakeApp())
    assert tuple(screen.shown[0][180, 300]) == webcam.WHITE


def test_camera_that_stops_is_reported(screen):
    with pytest.raises(SystemExit, match="stopped sending"):
        webcam.run(FakeCamera(frames=2), FakeDetector(), FakeApp())
    assert len(screen.shown) == 2


@pytest.mark.parametrize("arguments, number", [([], 0), (["--camera", "1"], 1)])
def test_camera_option(arguments, number):
    assert webcam.make_parser("").parse_args(arguments).camera == number


@pytest.mark.parametrize("number", [0, 1])
def test_opens_the_chosen_camera_and_releases_it(screen, monkeypatch, number):
    camera = FakeCamera()
    opened = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, _backend: opened.append(index) or camera)
    screen.keys = [ord("q")]

    webcam.start(FakeApp(), number)

    assert opened == [number]
    assert camera.released


def test_compressed_video_is_chosen_after_the_size():
    """Setting the size afterwards would switch back to raw video, at 5 FPS."""
    camera = FakeCamera()
    webcam.set_up_camera(camera)
    assert camera.settings[cv2.CAP_PROP_FRAME_WIDTH] == webcam.WIDTH
    assert camera.settings[cv2.CAP_PROP_FRAME_HEIGHT] == webcam.HEIGHT
    size_or_format = [
        setting
        for setting in camera.settings
        if setting not in (cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE)
    ]
    assert size_or_format[-1] == cv2.CAP_PROP_FOURCC


@pytest.mark.parametrize("fps, shortened", [(15, True), (30, False)])
def test_exposure_is_shortened_only_for_a_slow_camera(monkeypatch, fps, shortened):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(webcam, "measure_fps", lambda _camera: fps)
    camera = FakeCamera()
    webcam.set_up_camera(camera)
    assert (cv2.CAP_PROP_EXPOSURE in camera.settings) == shortened


def test_exposure_is_automatic_again_after_quitting(screen, monkeypatch):
    camera = FakeCamera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: camera)
    monkeypatch.setattr(webcam, "measure_fps", lambda _camera: 15)
    screen.keys = [ord("q")]
    webcam.start(FakeApp())
    assert list(camera.settings.items())[-1] == (cv2.CAP_PROP_AUTO_EXPOSURE, 1)


def test_unavailable_camera_is_explained(screen, monkeypatch):
    camera = FakeCamera(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: camera)

    with pytest.raises(SystemExit, match="Could not open camera 0"):
        webcam.start(FakeApp())
    assert camera.released
