"""Tests pinching, and starting and finishing strokes, with made-up hand positions."""

import math

import pytest

from air_drawing import FRAMES_TO_LET_GO, FRAMES_TO_START, AirDrawing
from pinching import pinch_position


def hand(x, y, gap=0, fist=False):
    """A hand 100 pixels in size, with `gap` pixels between thumb and index fingertips
    and (x, y) halfway between them."""
    points = [(x, y + 60)] * 21
    points[0] = (x, y + 160)  # wrist
    points[5] = (x - 20, y + 60)  # index knuckle
    points[9] = (x, y + 60)  # middle knuckle
    points[17] = (x + 40, y + 70)  # little knuckle
    points[4], points[8] = (x - gap / 2, y), (x + gap / 2, y)
    if fist:
        points[0] = (x, y + 60)  # the fingertips are curled in close to the wrist
        points[5] = points[9] = (x, y - 40)
    return points


def draw(drawing, positions, side="Right"):
    for x, y in positions:
        drawing.update({side: hand(x, y)})


def let_go(drawing, frames=FRAMES_TO_LET_GO):
    for _ in range(frames):
        drawing.update({"Right": hand(0, 0, gap=90)})


LINE = [(100 + 10 * i, 200) for i in range(30)]


def test_pinch_position_is_between_the_fingertips():
    assert pinch_position(hand(50, 80, gap=10), drawing=False) == (50, 80)


@pytest.mark.parametrize(
    "gap, drawing, pinching",
    [
        (15, False, True),
        (28, False, False),  # not close enough to start...
        (28, True, True),  # ...but close enough to carry on
        (40, False, False),  # a relaxed open hand
        (40, True, False),
    ],
)
def test_starting_needs_a_tighter_pinch_than_continuing(gap, drawing, pinching):
    assert (pinch_position(hand(50, 80, gap), drawing) is not None) == pinching


def test_a_fist_is_not_a_pinch():
    assert pinch_position(hand(50, 80, fist=True), drawing=False) is None


def test_letting_go_finishes_the_shape():
    drawing = AirDrawing()
    draw(drawing, LINE)
    assert drawing.shapes == []
    assert len(drawing.strokes["Right"]) == len(LINE)

    let_go(drawing)
    assert [shape.kind for shape in drawing.shapes] == ["line"]
    assert drawing.strokes == {}


def test_a_circle_drawn_in_the_air():
    drawing = AirDrawing()
    angles = [math.tau * i / 60 for i in range(61)]
    draw(drawing, [(300 + 100 * math.cos(a), 300 + 100 * math.sin(a)) for a in angles])
    let_go(drawing)
    assert [shape.kind for shape in drawing.shapes] == ["circle"]


@pytest.mark.parametrize("missing", [{}, {"Right": hand(0, 0, gap=90)}])
def test_a_few_bad_frames_do_not_cut_the_stroke(missing):
    drawing = AirDrawing()
    for _ in range(2):
        draw(drawing, LINE[:15])
        for _ in range(FRAMES_TO_LET_GO - 1):
            drawing.update(missing)
    assert drawing.shapes == []
    assert len(drawing.strokes["Right"]) == 30


def test_a_few_wrong_pinches_do_not_start_a_stroke():
    drawing = AirDrawing()
    for _ in range(5):
        draw(drawing, LINE[: FRAMES_TO_START - 1])
        drawing.update({"Right": hand(0, 0, gap=90)})
    assert drawing.strokes == {} and drawing.shapes == []


def test_a_fast_hand_does_not_start_a_stroke():
    """Motion blur makes a fast open hand look like a pinch."""
    drawing = AirDrawing()
    draw(drawing, [(100 + 50 * i, 200) for i in range(10)])
    assert drawing.strokes == {}


def test_drawing_can_speed_up_after_it_started():
    drawing = AirDrawing()
    draw(drawing, LINE[:5] + [(150 + 60 * i, 200) for i in range(10)])
    assert len(drawing.strokes["Right"]) == 15


def test_hand_leaving_the_picture_finishes_the_shape():
    drawing = AirDrawing()
    draw(drawing, LINE)
    for _ in range(FRAMES_TO_LET_GO):
        drawing.update({})
    assert len(drawing.shapes) == 1


def test_accidental_pinch_draws_nothing():
    drawing = AirDrawing()
    draw(drawing, [(100, 100), (105, 102), (103, 104)])
    let_go(drawing)
    assert drawing.shapes == []


def test_both_hands_draw_separately():
    drawing = AirDrawing()
    for x, y in LINE:
        drawing.update({"Right": hand(x, y), "Left": hand(x, y + 200)})
    for _ in range(FRAMES_TO_LET_GO):
        drawing.update({})
    assert sorted(shape.outline[0][1] for shape in drawing.shapes) == [200, 400]


def test_undo_and_clear():
    drawing = AirDrawing()
    drawing.undo()  # nothing to undo yet
    for _ in range(3):
        draw(drawing, LINE)
        let_go(drawing)
    first = drawing.shapes[0]

    drawing.undo()
    assert len(drawing.shapes) == 2
    assert drawing.shapes[0] is first

    draw(drawing, LINE)
    drawing.clear()
    assert drawing.shapes == [] and drawing.strokes == {}


def open_hand(x, y):
    """A flat, open hand 100 pixels in size with its palm at (x, y)."""
    points = [(x, y)] * 21
    points[0] = (x, y + 100)  # wrist
    points[4] = (x - 90, y + 10)  # thumb tip
    for finger, offset in enumerate([-30, 0, 25, 50]):
        knuckle = 5 + 4 * finger
        for joint, height in enumerate([0, 40, 65, 90]):
            points[knuckle + joint] = (x + offset, y - height)
    return points


def sweep(drawing, *stops, make_hand=open_hand, steps=8):
    """Move a hand from stop to stop."""
    for (x1, y1), (x2, y2) in zip(stops, stops[1:]):
        for i in range(1, steps + 1):
            position = x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps
            drawing.update({"Right": make_hand(*position)})


@pytest.fixture
def two_lines():
    """A line at y = 200 and another at y = 600."""
    drawing = AirDrawing()
    for offset in (0, 400):
        draw(drawing, [(x, y + offset) for x, y in LINE])
        for _ in range(FRAMES_TO_LET_GO):
            drawing.update({})
    return drawing


def test_wiping_erases_only_what_it_touches(two_lines):
    lower = two_lines.shapes[1]
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (450, 200))
    assert two_lines.shapes == [lower]
    assert two_lines.cloths["Right"] == ((450, 200), 100)


def test_erasing_includes_the_wiping_before_it_started(two_lines):
    """It takes two turns to be sure it's a wipe, but the first swings count too."""
    lower = two_lines.shapes[1]
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (150, 200))
    assert two_lines.shapes == [lower]


def test_wiping_with_the_thumb_against_the_hand(two_lines):
    def flat_hand(x, y):
        points = open_hand(x, y)
        points[4] = (x - 35, y - 65)  # thumb tip, beside the index finger
        return points

    lower = two_lines.shapes[1]
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (450, 200), make_hand=flat_hand)
    assert two_lines.shapes == [lower]


def test_wiping_up_and_down_works_too(two_lines):
    sweep(two_lines, (250, 50), (250, 750), (250, 50), (250, 750))
    assert len(two_lines.shapes) == 4  # both lines lost their middle


@pytest.mark.parametrize(
    "stops",
    [
        [(50, 200), (450, 200)],  # moving across once
        [(50, 200), (450, 200), (50, 200)],  # there and back
        [(200, 200), (230, 200), (200, 200), (230, 200), (200, 200)],  # trembling
    ],
)
def test_other_open_hand_movements_erase_nothing(two_lines, stops):
    before = two_lines.shapes
    sweep(two_lines, *stops)
    assert two_lines.shapes == before
    assert two_lines.cloths == {}


def test_slow_movements_erase_nothing(two_lines):
    before = two_lines.shapes
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (450, 200), steps=100)
    assert two_lines.shapes == before


def test_waving_a_fist_erases_nothing(two_lines):
    before = two_lines.shapes
    fist = lambda x, y: hand(x, y, gap=90, fist=True)
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (450, 200), make_hand=fist)
    assert two_lines.shapes == before


def test_opening_the_hand_after_drawing_keeps_the_shape():
    drawing = AirDrawing()
    draw(drawing, LINE)
    sweep(drawing, LINE[-1], (100, 200))
    assert [shape.kind for shape in drawing.shapes] == ["line"]


def test_erasing_stops_when_the_hand_closes_or_rests(two_lines):
    for pause in ({}, {"Right": open_hand(450, 600)}):
        sweep(two_lines, (50, 900), (450, 900), (50, 900), (450, 900))
        assert two_lines.cloths
        for _ in range(40):
            two_lines.update(pause)
        assert two_lines.cloths == {}

        before = two_lines.shapes
        sweep(two_lines, (250, 700), (250, 500))  # moving over a line isn't wiping any more
        assert two_lines.shapes == before


def test_undo_brings_back_a_whole_wipe_or_clear(two_lines):
    before = two_lines.shapes
    sweep(two_lines, (50, 200), (450, 200), (50, 200), (450, 200), (450, 600), (50, 600))
    assert two_lines.shapes == []
    two_lines.undo()
    assert two_lines.shapes == before

    two_lines.clear()
    two_lines.undo()
    assert two_lines.shapes == before
