"""Chords, and how a hand chooses one."""

import math

from wiping import FINGERS, WRIST

# The fret to hold on each string, from the lowest string to the highest. None = not played.
CHORDS = {
    "C": (None, 3, 2, 0, 1, 0),
    "G": (3, 2, 0, 0, 0, 3),
    "Am": (None, 0, 2, 2, 1, 0),
    "F": (1, 3, 3, 2, 1, 1),
    "Em": (0, 2, 2, 0, 0, 0),
}
OPEN_STRINGS = (0,) * 6
MUTE = "Mute"

FRAMES_TO_CHANGE = 3  # a sign must last this long, so passing shapes don't change the chord

THUMB_TIP, INDEX_KNUCKLE, LITTLE_KNUCKLE = 4, 5, 17


class FingerSigns:
    """Chooses a chord by the number of raised fingers. To add another way of choosing,
    such as real chord shapes, write a class with the same `recognize` and `legend`."""

    signs = (MUTE, "C", "G", "Am", "F", "Em")
    legend = ("Fist: mute", "1 finger: C", "2 fingers: G", "3 fingers: Am", "4 fingers: F", "Open hand: Em")

    def recognize(self, points):
        """The chord for a hand's 21 (x, y) points."""
        return self.signs[count_fingers(points)]


def count_fingers(points):
    """Raised fingers, from 0 to 5. The thumb only counts when all others are raised,
    because it often sticks out by itself."""

    def gap(a, b):
        return math.dist(points[a], points[b])

    raised = sum(gap(WRIST, tip) > 1.1 * gap(WRIST, joint) for joint, tip in FINGERS)
    thumb_out = gap(THUMB_TIP, LITTLE_KNUCKLE) > 1.35 * gap(INDEX_KNUCKLE, LITTLE_KNUCKLE)
    return 5 if raised == 4 and thumb_out else raised


class ChordHand:
    """Follows the hand that chooses chords, and ignores signs that are only passing by."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.chord = None  # stays the same while the hand isn't visible
        self._candidate = None
        self._frames = 0

    def update(self, points):
        """Call once per frame with the hand's points, or None if it isn't visible."""
        if points is None:
            self._frames = 0
            return
        chord = self.recognizer.recognize(points)
        self._frames = self._frames + 1 if chord == self._candidate else 1
        self._candidate = chord
        if self._frames >= FRAMES_TO_CHANGE:
            self.chord = chord

    @property
    def frets(self):
        """What each string plays: a fret number, or None for silence."""
        if self.chord == MUTE:
            return (None,) * 6
        return CHORDS.get(self.chord, OPEN_STRINGS)
