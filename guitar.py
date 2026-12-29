"""Play an air guitar in front of your webcam."""

import sys
import time

import cv2
import numpy as np

import webcam
from chords import CHORDS, MUTE, OPEN_STRINGS, ChordHand, FingerSigns
from hand_detector import HalvesDetector
from sound import Guitar, choose_speaker, list_speakers, play
from strumming import STRINGS, Strummer

INDEX_TIP, MIDDLE_KNUCKLE, MIDDLE_TIP = 8, 9, 12
# Where the strings are, as fractions of the picture's height.
TOP, BOTTOM = 0.42, 0.72
STRING_COLOR = (170, 190, 200)  # BGR
PLUCKED_COLOR = (0, 230, 255)
GOOD, MISSING = (80, 220, 80), (80, 80, 255)
GLOW_SECONDS = 0.4


class GuitarApp:
    """Turns the webcam into an air guitar.

    Raise fingers of your left hand, on the left half of the picture, to choose a chord:
    1 = C, 2 = G, 3 = Am, 4 = F, open hand = Em, fist = mute.
    Move your right hand up or down across the strings on the right half to strum.
    Strum faster to play louder. Press Q or Esc to quit."""

    title = "Air guitar (Q to quit)"
    help = "Left hand: chord   Right hand: strum up or down   Q quit"

    def __init__(self, guitar, recognizer, left_handed=False, speaker_name=""):
        self.guitar = guitar
        self.speaker_name = speaker_name
        self.sees_chord_hand = self.sees_strum_hand = False
        self.chord_hand = ChordHand(recognizer)
        self.left_handed = left_handed
        self._strummer = Strummer()
        self._plucked = [-GLOW_SECONDS] * STRINGS  # when each string last sounded

    def update(self, view, hands):
        """Hands are told apart by where they are, because that is more reliable than
        whether they look like a left or a right hand."""
        height, width = view.shape[:2]
        chord_points = strum_points = None
        for hand in hands:
            points = webcam.to_pixels(hand, view)
            on_the_left = points[MIDDLE_KNUCKLE][0] < width / 2
            if on_the_left != self.left_handed:
                chord_points = points
            else:
                strum_points = points

        self.sees_chord_hand = chord_points is not None
        self.sees_strum_hand = strum_points is not None

        before = self.chord_hand.chord
        self.chord_hand.update(chord_points)
        if self.chord_hand.chord == MUTE != before:
            self.guitar.mute()

        position = None
        if strum_points:
            # Two fingertips together are steadier than one.
            y = (strum_points[INDEX_TIP][1] + strum_points[MIDDLE_TIP][1]) / 2
            position = (y / height - TOP) / (BOTTOM - TOP) * (STRINGS - 1)
        now = time.perf_counter()
        for pluck in self._strummer.update(position, now):
            fret = self.chord_hand.frets[pluck.string]
            if fret is not None:
                self.guitar.pluck(pluck.string, fret, pluck.strength, pluck.delay)
                self._plucked[pluck.string] = now

    def draw(self, view):
        height, width = view.shape[:2]
        left, right = (0, width // 2) if self.left_handed else (width // 2, width)
        now = time.perf_counter()
        for string in range(STRINGS):
            y = int((TOP + (BOTTOM - TOP) * string / (STRINGS - 1)) * height)
            glow = max(0, 1 - (now - self._plucked[string]) / GLOW_SECONDS)
            color = np.array(STRING_COLOR) * (1 - glow) + np.array(PLUCKED_COLOR) * glow
            thickness = round(5 - 0.6 * string + 4 * glow)  # low strings are thicker
            cv2.line(view, (left, y), (right, y), color.tolist(), thickness, cv2.LINE_AA)

        chord_x, strum_x = (width // 2 + 20, 10) if self.left_handed else (10, width // 2 + 20)
        for i, line in enumerate(self.chord_hand.recognizer.legend):
            chosen = self.chord_hand.chord is not None and line.endswith(
                f": {self.chord_hand.chord}" if self.chord_hand.chord != MUTE else ": mute"
            )
            webcam.draw_text(view, line, (chord_x, 112 + 32 * i), PLUCKED_COLOR if chosen else webcam.WHITE)

        chord_text = "Chord hand: OK" if self.sees_chord_hand else "Chord hand: show it on this side"
        strum_text = "Strum hand: OK" if self.sees_strum_hand else "Strum hand: show it on this side"
        webcam.draw_text(view, chord_text, (chord_x, 75), GOOD if self.sees_chord_hand else MISSING)
        webcam.draw_text(view, strum_text, (strum_x, 75), GOOD if self.sees_strum_hand else MISSING)
        webcam.draw_text(view, f"Sound: {self.speaker_name}", (10, height - 50))

    def press(self, key):
        pass


def play_test(guitar, speaker_name):
    print(f"Playing four chords on: {speaker_name}")
    for name in ("C", "G", "Am", "F"):
        print(f"  {name}")
        for string, fret in enumerate(CHORDS[name]):
            if fret is not None:
                guitar.pluck(string, fret, 0.8, 0.012 * string)
        time.sleep(1.2)
    print("Heard nothing? Turn up the volume, or add one of these to use another output:")


def main():
    parser = webcam.make_parser(GuitarApp.__doc__)
    parser.add_argument("--left-handed", action="store_true", help="strum with the left hand")
    parser.add_argument("--test-sound", action="store_true", help="play four chords, without the camera")
    parser.add_argument("--speaker", default="", metavar="NAME", help="sound output, or a part of its name")
    args = parser.parse_args()
    try:
        speakers = list_speakers()
        speaker = choose_speaker(speakers, args.speaker)
        guitar = Guitar(speaker.rate, [*CHORDS.values(), OPEN_STRINGS])
        stream = play(guitar, speaker)
    except Exception as error:  # sounddevice raises several kinds
        sys.exit(f"Could not open the sound output: {error}")
    with stream:
        if args.test_sound:
            play_test(guitar, speaker.name)
            for other in speakers:
                if other != speaker:
                    print(f'  --speaker "{other.name}"')
        else:
            app = GuitarApp(guitar, FingerSigns(), args.left_handed, speaker.name)
            webcam.start(app, args.camera, HalvesDetector)


if __name__ == "__main__":
    main()
