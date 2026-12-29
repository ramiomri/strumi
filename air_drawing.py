"""Draws in the air: pinch to draw, let go to finish a shape, wipe with an open hand to erase."""

import math

from pinching import hand_size, pinch_position
from shapes import erase, recognize
from wiping import PALM, Wipe

# Frames a pinch must last before drawing starts, so one bad frame doesn't start it.
FRAMES_TO_START = 3
# Fastest movement per frame that can start drawing, as a fraction of the hand's size.
# A fast open hand blurs, and then looks as if it were pinching.
MAX_START_SPEED = 0.2
# Frames without a pinch before a stroke ends, so one bad frame doesn't cut it in two.
FRAMES_TO_LET_GO = 4
SMOOTHING = 0.5  # 0 = follows the hand exactly; closer to 1 = smoother but slower
MIN_SIZE = 40  # pixels; smaller strokes are treated as accidental pinches


class AirDrawing:
    """Keeps the finished shapes, and the stroke each hand is drawing right now."""

    def __init__(self):
        self.shapes = []
        self.strokes = {}  # hand side -> list of (x, y) pixels
        self.cloths = {}  # hand side -> ((x, y), radius) while that hand is erasing
        self._starting = {}  # hand side -> points of a pinch that isn't a stroke yet
        self._frames_without_pinch = {}
        self._wipes = {}
        self._history = []  # earlier versions of `shapes`, for undo

    def update(self, hands):
        """Call once per frame with {side: 21 (x, y) pixel points} for the visible hands."""
        for side in {*hands, *self.strokes, *self._starting}:
            drawing = side in self.strokes
            position = pinch_position(hands[side], drawing) if side in hands else None
            if position and drawing:
                self._frames_without_pinch[side] = 0
                self._add_point(side, position)
            elif position:
                self._start(side, position, MAX_START_SPEED * hand_size(hands[side]))
            elif not drawing:
                self._starting.pop(side, None)
            else:
                self._frames_without_pinch[side] += 1
                if self._frames_without_pinch[side] >= FRAMES_TO_LET_GO:
                    self._finish(side)

        self.cloths.clear()
        for side in {*hands, *self._wipes}:
            if side in self.strokes:
                self._wipes.pop(side, None)
            else:
                self._wipe(side, hands.get(side))

    def undo(self):
        """Take back the last shape, wipe or clear."""
        if self._history:
            self.shapes = self._history.pop()

    def clear(self):
        if self.shapes:
            self._change_shapes([])
        self.strokes.clear()

    def _change_shapes(self, shapes):
        self._history.append(self.shapes)
        self.shapes = shapes

    def _wipe(self, side, points):
        wipe = self._wipes.setdefault(side, Wipe())
        was_active = wipe.active
        path = wipe.update(points)
        if not path:
            return
        if not was_active:
            wipe.can_undo = False
        radius = hand_size(points)
        self.cloths[side] = points[PALM], radius
        shapes = [piece for shape in self.shapes for piece in erase(shape, path, radius)]
        if shapes == self.shapes:
            return
        if wipe.can_undo:
            self.shapes = shapes
        else:  # one undo brings back everything a wipe erased
            self._change_shapes(shapes)
            wipe.can_undo = True

    def _start(self, side, position, max_distance):
        points = self._starting.setdefault(side, [])
        if points and math.dist(points[-1], position) > max_distance:
            points.clear()
        points.append(position)
        if len(points) >= FRAMES_TO_START:
            self.strokes[side] = self._starting.pop(side)
            self._frames_without_pinch[side] = 0

    def _add_point(self, side, position):
        stroke = self.strokes[side]
        smooth = [
            SMOOTHING * old + (1 - SMOOTHING) * new for old, new in zip(stroke[-1], position)
        ]
        stroke.append(tuple(smooth))

    def _finish(self, side):
        stroke = self.strokes.pop(side)
        xs, ys = zip(*stroke)
        if max(max(xs) - min(xs), max(ys) - min(ys)) >= MIN_SIZE:
            self._change_shapes([*self.shapes, recognize(stroke)])
