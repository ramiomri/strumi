"""Spots an open hand wiping back and forth, like cleaning a window with a cloth."""

import math

from pinching import hand_size

WRIST, PALM = 0, 9  # the middle finger's knuckle is about the center of an open hand
FINGERS = [(6, 8), (10, 12), (14, 16), (18, 20)]  # middle joint and tip of each finger

SWING = 0.6  # how far a movement must go to count, as a fraction of the hand's size
TURNS_TO_START = 2  # changes of direction before erasing starts
FRAMES_PER_SWING = 30  # a slower movement, or a pause this long, ends the wipe
FRAMES_TO_STOP = 10  # frames without an open hand that end the wipe; fast hands blur


def is_open_hand(points):
    """Whether all four fingers are straight. The thumb may be anywhere."""

    def from_wrist(point):
        return math.dist(points[WRIST], points[point])

    return all(from_wrist(tip) > 1.1 * from_wrist(joint) for joint, tip in FINGERS)


class Wipe:
    """Follows one hand. Erasing only starts once the hand has moved back and forth, so
    opening or moving a hand after drawing doesn't erase anything."""

    def __init__(self):
        self._restart()

    def update(self, points):
        """Call once per frame with the hand's points, or None if it isn't visible.
        Returns the path to erase, which is empty when the hand isn't wiping."""
        if points is None or not is_open_hand(points):
            self._frames_not_open += 1
            if self._frames_not_open >= FRAMES_TO_STOP:
                self._restart()
            return []
        self._frames_not_open = 0

        position = points[PALM]
        self._path.append(position)
        self._frames_since_turn += 1
        if self._changed_direction(position, SWING * hand_size(points)):
            self._frames_since_turn = 0
            if sum(self._turns) == 1:
                self._path = [position]  # the way to the first turn wasn't wiping yet
        elif self._frames_since_turn > FRAMES_PER_SWING:
            self._restart()
            self._path.append(position)
            return []

        self.active = self.active or max(self._turns) >= TURNS_TO_START
        if not self.active:
            return []
        path, self._path = self._path, [position]
        return path

    def _restart(self):
        self.active = False
        self._path = []  # positions that haven't been erased yet
        self._furthest = None  # how far the current movement got, for x and y
        self._direction = [0, 0]  # -1 or 1, or 0 before the first movement
        self._turns = [0, 0]
        self._frames_since_turn = 0
        self._frames_not_open = 0

    def _changed_direction(self, position, swing):
        if self._furthest is None:
            self._furthest = list(position)
        turned = False
        for axis in (0, 1):  # sideways and up-down, so any direction and circles work
            moved = position[axis] - self._furthest[axis]
            direction = math.copysign(1, moved)
            if direction == self._direction[axis]:
                self._furthest[axis] = position[axis]
            elif abs(moved) >= swing:
                if self._direction[axis]:
                    self._turns[axis] += 1
                    turned = True
                self._direction[axis] = direction
                self._furthest[axis] = position[axis]
        return turned
