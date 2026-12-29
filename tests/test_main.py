"""Tests the drawing app with a simulated hand. Your webcam stays off."""

import pytest

import main
import webcam
from conftest import NO_KEY, FakeCamera
from hand_detector import Hand


def pinching_hand(x):
    """A hand holding a pinch, `x` across the camera image."""
    points = [(x, 0.5, 0.0)] * 21
    points[0] = (x, 0.95, 0.0)  # wrist
    points[4] = points[8] = (x, 0.3, 0.0)  # thumb and index fingertips
    return Hand("Right", 0.9, points)


class DrawingDetector:
    """Draws a line, then the hand disappears, over and over."""

    def __init__(self):
        self.frame = -1

    def detect(self, _frame):
        self.frame += 1
        step = self.frame % 14
        return [pinching_hand(0.2 + 0.04 * step)] if step < 10 else []


def shows_a_shape(frame):
    return (frame == main.SHAPE_COLOR).all(axis=2).any()


@pytest.mark.parametrize("key", ["z", "Z", "c", "C"])
def test_drawn_shape_stays_until_undo_or_clear(screen, key):
    # The first line is finished on frame 13, and the next one not before frame 27.
    screen.keys = [NO_KEY] * 16 + [ord(key), NO_KEY, ord("q")]
    webcam.run(FakeCamera(), DrawingDetector(), main.DrawingApp())

    shape_visible = [shows_a_shape(frame) for frame in screen.shown]
    assert shape_visible == [False] * 13 + [True] * 4 + [False] * 2


def test_stroke_is_visible_while_drawing(screen):
    screen.keys = [NO_KEY] * 5 + [ord("q")]
    webcam.run(FakeCamera(), DrawingDetector(), main.DrawingApp())
    assert (screen.shown[-1] == main.STROKE_COLOR).all(axis=2).any()
