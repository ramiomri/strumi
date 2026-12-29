"""Tests turning rough strokes into clean shapes."""

import math

import numpy as np
import pytest

from shapes import Shape, erase, recognize


def along(corners, count=80):
    """Points spaced along straight lines between corners."""
    corners = np.array(corners, float)
    steps = np.linspace(0, len(corners) - 1, count)
    return np.column_stack([np.interp(steps, range(len(corners)), axis) for axis in corners.T])


def ellipse(width, height, start=0.0, end=2 * math.pi):
    angles = np.linspace(start, end, 80)
    return np.column_stack([300 + width / 2 * np.cos(angles), 300 + height / 2 * np.sin(angles)])


def shaky(points, amount=4):
    """Add a slow wobble plus a small tremor, like a hand in the air."""
    t = np.linspace(0, 2 * math.pi, len(points))
    wobble = np.column_stack([np.sin(3 * t), np.cos(2 * t)]) * amount
    return points + wobble + np.random.default_rng(1).normal(0, amount / 4, points.shape)


SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300), (100, 100)]
TRIANGLE = [(200, 100), (320, 300), (80, 300), (200, 100)]


@pytest.mark.parametrize(
    "stroke, kind",
    [
        (along([(100, 100), (400, 250)]), "line"),
        (ellipse(200, 200), "circle"),
        (ellipse(200, 165), "circle"),  # not quite round, as people draw them
        (ellipse(300, 140), "oval"),
        (along(TRIANGLE), "triangle"),
        (along(SQUARE), "rectangle"),
        (along([(100, 100), (400, 100), (400, 220), (100, 220), (100, 100)]), "rectangle"),
    ],
)
def test_rough_strokes_become_clean_shapes(stroke, kind):
    assert recognize(stroke).kind == kind
    assert recognize(shaky(stroke)).kind == kind
    assert recognize(shaky(stroke)[::-1]).kind == kind  # drawn the other way round


def test_ends_do_not_have_to_meet_exactly():
    assert recognize(ellipse(200, 200, end=2 * math.pi - 0.5)).kind == "circle"  # a gap
    assert recognize(ellipse(200, 200, end=2 * math.pi + 0.5)).kind == "circle"  # an overlap


@pytest.mark.parametrize(
    "stroke",
    [
        ellipse(200, 200, 0.8, 5.5),  # the letter C
        along([(100, 100), (200, 300), (300, 100), (400, 300)]),  # a zigzag
        ellipse(200, 200, end=4 * math.pi),  # round twice
    ],
)
def test_other_strokes_stay_as_drawn(stroke):
    shape = recognize(stroke)
    assert shape.kind == "freehand"
    assert not shape.closed
    assert np.allclose(shape.outline[[0, -1]], stroke[[0, -1]], atol=0.01)


def test_clean_circle_matches_the_drawn_one():
    shape = recognize(shaky(ellipse(200, 200)))
    distances = np.linalg.norm(shape.outline - (300, 300), axis=1)
    assert shape.closed
    assert np.ptp(distances) < 10
    assert distances.mean() == pytest.approx(100, abs=8)


def test_clean_rectangle_is_straight_and_matches_the_drawn_one():
    shape = recognize(shaky(along(SQUARE)))
    assert len(shape.outline) == 4
    xs, ys = shape.outline.T
    assert len(set(xs.round(3))) == len(set(ys.round(3))) == 2
    assert sorted(set(xs.round(3))) == pytest.approx([100, 300], abs=12)
    assert sorted(set(ys.round(3))) == pytest.approx([100, 300], abs=12)


def test_tilted_rectangle_stays_tilted():
    turn = math.radians(30)
    matrix = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    shape = recognize((along(SQUARE) - 200) @ matrix.T + 200)
    assert shape.kind == "rectangle"
    side = shape.outline[1] - shape.outline[0]
    assert math.degrees(math.atan2(side[1], side[0])) % 90 == pytest.approx(30, abs=2)


def test_erasing_the_middle_of_a_line_leaves_both_ends():
    line = Shape("line", np.array([(100, 100), (500, 100)]), closed=False)
    pieces = erase(line, [(300, 50), (300, 150)], radius=50)
    ends = sorted((piece.outline[:, 0].min(), piece.outline[:, 0].max()) for piece in pieces)
    assert np.allclose(ends, [(100, 250), (350, 500)], atol=6)


@pytest.mark.parametrize("corner", range(4))
def test_erasing_a_corner_leaves_one_open_piece(corner):
    square = Shape("rectangle", np.array(SQUARE[:4]), closed=True)
    pieces = erase(square, [SQUARE[corner]], radius=40)
    assert len(pieces) == 1
    assert not pieces[0].closed
    distances = np.linalg.norm(pieces[0].outline - SQUARE[corner], axis=1)
    assert distances.min() > 40


def test_erasing_covers_the_way_between_two_positions():
    """A fast hand moves far between two frames."""
    line = Shape("line", np.array([(300, 0), (300, 200)]), closed=False)
    assert erase(line, [(0, 100), (600, 100)], radius=120) == []


def test_untouched_shape_stays_the_same():
    circle = recognize(ellipse(200, 200))
    assert erase(circle, [(300, 300)], radius=50) == [circle]
