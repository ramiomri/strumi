"""Turns a hand moving across six strings on the screen into plucked strings."""

from dataclasses import dataclass

STRINGS = 6
# Speeds in strings per second. Slower movements don't play, so a resting hand is silent.
MIN_SPEED = 4
FULL_SPEED = 60  # as loud as it gets
SOFTEST = 0.35
# A fast strum crosses several strings between two pictures. They are played one after
# another, as on a real guitar, but spread over this many seconds at most.
MAX_SPREAD = 0.045
MAX_GAP = 0.2  # seconds a fast, blurred hand may be lost in the middle of a strum


@dataclass
class Pluck:
    string: int  # 0 = lowest
    strength: float  # from SOFTEST to 1
    delay: float  # seconds from now


class Strummer:
    def __init__(self):
        self._position = None
        self._time = 0.0

    def update(self, position, now) -> list[Pluck]:
        """Call once per frame. `position` is where the hand is: 0 on the lowest string,
        1 on the next, and so on, or None if it isn't visible. `now` is in seconds."""
        if position is None:
            return []
        start, elapsed = self._position, now - self._time
        self._position, self._time = position, now
        if start is None or not 0 < elapsed <= MAX_GAP:
            return []

        distance = abs(position - start)
        speed = distance / elapsed
        if speed < MIN_SPEED:
            return []
        if position > start:
            crossed = [string for string in range(STRINGS) if start < string <= position]
        else:
            crossed = [string for string in reversed(range(STRINGS)) if position <= string < start]
        strength = SOFTEST + (1 - SOFTEST) * min(speed / FULL_SPEED, 1)
        per_string = min(elapsed, MAX_SPREAD) / max(distance, STRINGS - 1)
        return [Pluck(string, strength, i * per_string) for i, string in enumerate(crossed)]
