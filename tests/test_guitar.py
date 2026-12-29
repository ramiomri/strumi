"""Tests the air guitar with made-up hands. No webcam is used and no sound is played."""

import numpy as np
import pytest

import guitar
import webcam
from chords import CHORDS, FRAMES_TO_CHANGE, MUTE, ChordHand, FingerSigns, count_fingers
from conftest import FakeCamera
from hand_detector import Hand
from sound import FADE_SECONDS, OPEN_FREQUENCIES, Guitar, Speaker, choose_speaker, string_sound
from strumming import MAX_SPREAD, SOFTEST, Strummer

RATE = 48000
FRAME = 1 / 30


def sign(fingers, x=0.0, y=0.0):
    """An upright hand 100 in size at (x, y), with this many raised fingers. 5 = thumb too."""
    points = [(x, y)] * 21
    points[0] = (x, y + 100)
    points[4] = (x - 90, y + 20) if fingers == 5 else (x + 10, y + 30)
    for finger, offset in enumerate([-30, 0, 25, 50]):
        heights = [0, 40, 65, 90] if finger < fingers else [0, 30, 10, -20]
        for joint, height in enumerate(heights):
            points[5 + 4 * finger + joint] = (x + offset, y - height)
    return points


# --- Chords


@pytest.mark.parametrize("fingers", range(6))
def test_count_fingers(fingers):
    assert count_fingers(sign(fingers)) == fingers


def test_thumb_is_ignored_unless_the_hand_is_open():
    points = sign(2)
    points[4] = (-90, 20)
    assert count_fingers(points) == 2


def test_every_sign_has_a_chord_and_a_legend():
    signs = FingerSigns.signs
    assert set(signs) == {MUTE, *CHORDS}
    assert all(chord.lower() in line.lower() for chord, line in zip(signs, FingerSigns.legend))


def test_chord_changes_only_when_a_sign_is_held():
    hand = ChordHand(FingerSigns())
    for _ in range(FRAMES_TO_CHANGE):
        hand.update(sign(1))
    assert hand.chord == "C"
    for _ in range(FRAMES_TO_CHANGE - 1):
        hand.update(sign(2))
    hand.update(sign(3))
    assert hand.chord == "C"
    hand.update(None)
    assert hand.chord == "C"  # keeps playing while the hand is out of sight


# --- Strumming


def strum(*positions, strummer=None):
    strummer = strummer or Strummer()
    return [
        pluck
        for i, position in enumerate(positions)
        for pluck in strummer.update(position, 1 + i * FRAME)
    ]


def test_down_and_up_strums_play_all_strings_in_order():
    assert [pluck.string for pluck in strum(-1, 1.5, 4, 6)] == [0, 1, 2, 3, 4, 5]
    assert [pluck.string for pluck in strum(6, 4, 1.5, -1)] == [5, 4, 3, 2, 1, 0]


def test_no_string_is_played_twice_or_skipped_when_stopping_on_it():
    assert [pluck.string for pluck in strum(1, 2, 3)] == [2, 3]
    assert [pluck.string for pluck in strum(1, 2, 1)] == [2, 1]


def test_strum_in_one_frame_is_spread_out_in_time():
    delays = [pluck.delay for pluck in strum(-1, 6)]
    assert delays[0] == 0
    assert delays == sorted(set(delays))
    assert delays[-1] <= MAX_SPREAD


def test_faster_strums_are_louder():
    slow, fast = strum(-1, 0.5)[0], strum(-1, 5)[0]
    assert SOFTEST < slow.strength < fast.strength <= 1


def test_resting_hand_plays_nothing():
    assert strum(*[2 + 0.05 * (-1) ** i for i in range(20)]) == []


def test_strum_survives_a_short_loss_of_the_hand_but_not_a_long_one():
    assert len(strum(-1, None, None, 6)) == 6
    assert strum(-1, *[None] * 8, 6) == []


# --- Sound


def loudness(samples):
    return float(np.sqrt(np.mean(np.square(samples))))


# 477.6 is halfway between two whole-number periods, where the pitch is hardest to get right.
@pytest.mark.parametrize("frequency", [82.41, 146.83, 392.0, 477.6])
def test_strings_are_in_tune_and_fade_away(frequency):
    sound = string_sound(frequency, RATE, 0.7)
    spectrum = np.abs(np.fft.rfft(sound[:RATE] * np.hanning(RATE), RATE * 8))
    low, high = int(frequency * 0.94 * 8), int(frequency * 1.06 * 8)
    measured = (low + spectrum[low:high].argmax()) / 8
    assert abs(1200 * np.log2(measured / frequency)) < 5  # hundredths of a semitone
    assert loudness(sound[RATE : RATE + 4800]) < 0.5 * loudness(sound[:4800])


@pytest.fixture(scope="module")
def sounds():
    return Guitar(RATE, [(0, 1, None, None, None, None)])


@pytest.fixture
def instrument(sounds):
    """A silent guitar that can play frets 0 and 1 of the lowest two strings."""
    sounds._new.clear()
    sounds._playing.clear()
    sounds._ending.clear()
    return sounds


def test_guitar_is_silent_until_plucked_and_after_the_sound_ends(instrument):
    assert not instrument.mix(480).any()
    instrument.pluck(0, 0, 1)
    assert loudness(instrument.mix(4800)) > 0.02
    for _ in range(60):
        instrument.mix(4800)
    assert not instrument.mix(480).any()


def test_delay_and_block_size_do_not_change_the_sound(instrument):
    instrument.pluck(0, 0, 1, delay=0.01)
    whole = instrument.mix(4800)
    assert not whole[:480].any() and whole[480:960].any()

    instrument._playing.clear()
    instrument.pluck(0, 0, 1, delay=0.01)
    assert np.allclose(np.concatenate([instrument.mix(100) for _ in range(48)]), whole)


def test_a_string_plays_one_note_at_a_time_and_mute_stops_all(instrument):
    instrument.pluck(0, 0, 1)
    instrument.pluck(1, 1, 1)
    instrument.mix(4800)
    instrument.pluck(0, 0, 1)
    instrument.mix(4800)
    assert len(instrument._playing) == 2 and not instrument._ending

    instrument.mute()
    fading = instrument.mix(4800)
    end = int(FADE_SECONDS * RATE)
    assert fading[: end // 2].any() and not fading[end:].any()


def test_full_strum_is_never_too_loud():
    guitar_ = Guitar(RATE, [CHORDS["G"]])
    for string, fret in enumerate(CHORDS["G"]):
        guitar_.pluck(string, fret, 1)
    assert np.abs(guitar_.mix(RATE)).max() <= 1


def test_choosing_a_speaker():
    headset, monitor = Speaker(5, "Headset (HyperX)", 48000), Speaker(3, "ASUS monitor", 48000)
    assert choose_speaker([headset, monitor]) is headset  # the one Windows uses
    assert choose_speaker([headset, monitor], "asus") is monitor
    with pytest.raises(ValueError, match="ASUS monitor"):
        choose_speaker([headset, monitor], "radio")


# --- The app


class FakeGuitar:
    def __init__(self):
        self.played = []
        self.mutes = 0

    def pluck(self, string, fret, strength, delay):
        self.played.append((string, fret))

    def mute(self):
        self.mutes += 1


class Player:
    """Plays the app frame by frame. Positions are fractions of the mirrored picture."""

    def __init__(self, monkeypatch, left_handed=False):
        self.now = 1.0
        monkeypatch.setattr(guitar.time, "perf_counter", lambda: self.now)
        self.guitar = FakeGuitar()
        self.app = guitar.GuitarApp(self.guitar, FingerSigns(), left_handed)
        self.view = np.zeros((720, 1280, 3), np.uint8)

    def frame(self, fingers=None, chord_x=0.25, strum_y=None, strum_x=0.75):
        hands = []
        if fingers is not None:
            hands.append(self.hand(sign(fingers, chord_x * 1280, 360)))
        if strum_y is not None:
            hands.append(self.hand([(strum_x * 1280, strum_y * 720)] * 21))
        self.now += FRAME
        self.app.update(self.view, hands)

    @staticmethod
    def hand(points):
        # Both labelled "Left", because the app must not depend on the label.
        return Hand("Left", 0.9, [(1 - x / 1280, y / 720, 0.0) for x, y in points])


@pytest.mark.parametrize("fingers, chord", list(enumerate(FingerSigns.signs)))
def test_strum_plays_the_chosen_chord(monkeypatch, fingers, chord):
    player = Player(monkeypatch)
    for _ in range(FRAMES_TO_CHANGE):
        player.frame(fingers)
    player.frame(fingers, strum_y=0.3)
    player.frame(fingers, strum_y=0.8)
    frets = CHORDS.get(chord, (None,) * 6)
    assert player.guitar.played == [(s, fret) for s, fret in enumerate(frets) if fret is not None]


def test_open_strings_sound_before_a_chord_is_chosen(monkeypatch):
    player = Player(monkeypatch)
    player.frame(strum_y=0.3)
    player.frame(strum_y=0.8)
    assert player.guitar.played == [(string, 0) for string in range(6)]


def test_fist_mutes_once(monkeypatch):
    player = Player(monkeypatch)
    for fingers in [1] * 5 + [0] * 10:
        player.frame(fingers)
    assert player.guitar.mutes == 1


def test_left_handed_swaps_the_sides(monkeypatch):
    player = Player(monkeypatch, left_handed=True)
    for _ in range(FRAMES_TO_CHANGE):
        player.frame(2, chord_x=0.75)
    for y in (0.3, 0.8):
        player.frame(2, chord_x=0.75, strum_y=y, strum_x=0.25)
    assert player.guitar.played == list(enumerate(CHORDS["G"]))


@pytest.mark.parametrize("left_handed", [False, True])
def test_strings_and_chosen_chord_are_shown(monkeypatch, left_handed):
    player = Player(monkeypatch, left_handed)
    for _ in range(FRAMES_TO_CHANGE):
        player.frame(1, chord_x=0.75 if left_handed else 0.25)
    player.app.draw(player.view)
    strings = player.view[int(guitar.TOP * 720)]
    left, right = strings[320].any(), strings[960].any()
    assert (left, right) == ((True, False) if left_handed else (False, True))
    assert (player.view == guitar.PLUCKED_COLOR).all(axis=2).any()


def test_app_tells_which_hands_it_sees(monkeypatch):
    player = Player(monkeypatch)
    player.frame()
    assert not player.app.sees_chord_hand and not player.app.sees_strum_hand
    player.frame(1)
    assert player.app.sees_chord_hand and not player.app.sees_strum_hand
    player.frame(strum_y=0.2)
    assert not player.app.sees_chord_hand and player.app.sees_strum_hand


def test_sound_test_plays_four_chords(monkeypatch):
    monkeypatch.setattr(guitar.time, "sleep", lambda _seconds: None)
    fake = FakeGuitar()
    guitar.play_test(fake, "test speaker")
    assert len(fake.played) == 5 + 6 + 5 + 6


def test_app_runs_in_the_webcam_window(screen):
    screen.keys = [ord("x"), ord("q")]

    class NoHands:
        def detect(self, _frame):
            return []

    webcam.run(FakeCamera(), NoHands(), guitar.GuitarApp(FakeGuitar(), FingerSigns()))
    assert len(screen.shown) == 2


def test_every_note_a_chord_needs_is_prepared():
    prepared = Guitar(8000, [*CHORDS.values(), guitar.OPEN_STRINGS])
    for frets in [*CHORDS.values(), guitar.OPEN_STRINGS]:
        for string, fret in enumerate(frets):
            if fret is not None:
                prepared.pluck(string, fret, 0.5)
    assert len(OPEN_FREQUENCIES) == 6
