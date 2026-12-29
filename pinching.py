"""Spots a thumb and index finger pinching."""

import math

WRIST, THUMB_TIP, INDEX_KNUCKLE, INDEX_TIP, MIDDLE_KNUCKLE, LITTLE_KNUCKLE = 0, 4, 5, 8, 9, 17

# Gap between thumb and index fingertips, as a fraction of the hand's size. Letting go
# needs a bigger gap than starting, so the pen doesn't flicker. A relaxed open hand
# measures about 0.4.
START_PINCH = 0.22
STOP_PINCH = 0.35


def hand_size(points):
    # Two measurements, because a hand turned sideways or tilted looks shorter in one.
    return max(
        math.dist(points[WRIST], points[MIDDLE_KNUCKLE]),
        math.dist(points[INDEX_KNUCKLE], points[LITTLE_KNUCKLE]),
    )


def pinch_position(points, drawing):
    """Where the pen is, or None if the hand isn't pinching. `points` are the hand's
    21 (x, y) points in pixels; `drawing` is whether this hand is already drawing."""

    def gap(a, b):
        return math.dist(points[a], points[b])

    if gap(THUMB_TIP, INDEX_TIP) >= hand_size(points) * (STOP_PINCH if drawing else START_PINCH):
        return None
    # In a fist the two tips can touch as well, but the index tip is curled into the palm.
    if gap(WRIST, INDEX_TIP) < 0.9 * gap(WRIST, INDEX_KNUCKLE):
        return None
    (x1, y1), (x2, y2) = points[THUMB_TIP], points[INDEX_TIP]
    return (x1 + x2) / 2, (y1 + y2) / 2
