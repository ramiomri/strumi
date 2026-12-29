"""Computes and plays guitar sounds. No recordings are needed."""

from collections import deque
from dataclasses import dataclass

import numpy as np

# Frequencies of the open strings, from the lowest to the highest: E A D G B E.
OPEN_FREQUENCIES = (82.41, 110.0, 146.83, 196.0, 246.94, 329.63)
SECONDS = 5
FADE_SECONDS = 0.008  # when a sound is cut off; stopping at once would click
VOLUME = 0.32


def string_sound(frequency, rate, brightness):
    """A plucked string, by the Karplus-Strong method: a short burst of noise goes round
    and round, and loses a bit of its high tones and loudness each time."""
    period = round(rate / frequency)
    tones = np.fft.rfft(np.random.default_rng(period).uniform(-1, 1, period))
    number = np.arange(len(tones))
    tones *= np.exp(-number / (4 + 30 * brightness))  # a harder pluck has more high tones
    tones *= np.sin(np.pi * number * 0.18)  # plucked at 18% of the string's length
    wave = np.fft.irfft(tones, period)
    wave /= np.abs(wave).max()

    rounds = int(SECONDS * rate / period) + 2
    loss = 10 ** (-3 / (frequency * 8 * (110 / frequency) ** 0.4))  # low strings ring longer
    softening = 0.5 * min(1, (82 / frequency) ** 0.8)
    waves = np.empty((rounds, period), np.float32)
    for i in range(rounds):
        waves[i] = wave
        wave = loss * ((1 - softening) * wave + softening * np.roll(wave, 1))
    # The period is a whole number of samples, so correct the small error in pitch.
    # `np.roll` keeps each round exactly one period long.
    samples = waves.ravel()
    positions = np.arange(int(SECONDS * rate)) * (frequency * period / rate)
    sound = np.interp(positions, np.arange(len(samples)), samples)
    fade = int(0.05 * rate)
    sound[-fade:] *= np.linspace(1, 0, fade)
    return sound.astype(np.float32)


class Guitar:
    """Mixes the six strings. `pluck` and `mute` can be called while `mix` runs in the
    sound card's thread."""

    def __init__(self, rate, chords):
        self.rate = rate
        self._sounds = {
            note: (self._sound(*note, 0.15), self._sound(*note, 1.0))
            for note in {(string, fret) for frets in chords for string, fret in enumerate(frets) if fret is not None}
        }
        self._new = deque()  # requests from other threads: (string, sound or None, delay)
        self._playing = {}  # string -> [sound, position]; the position is negative before it starts
        self._ending = []  # sounds that are fading out

    def _sound(self, string, fret, brightness):
        return string_sound(OPEN_FREQUENCIES[string] * 2 ** (fret / 12), self.rate, brightness)

    def pluck(self, string, fret, strength, delay=0.0):
        soft, hard = self._sounds[string, fret]
        sound = strength * ((1 - strength) * soft + strength * hard)
        self._new.append((string, sound, int(delay * self.rate)))

    def mute(self):
        for string in range(len(OPEN_FREQUENCIES)):
            self._new.append((string, None, 0))

    def mix(self, count):
        """The next `count` samples of all strings together."""
        while self._new:
            string, sound, delay = self._new.popleft()
            self._cut(string, delay)
            if sound is not None:
                self._playing[string] = [sound, -delay]

        output = np.zeros(count, np.float32)
        for string, playing in list(self._playing.items()):
            if self._add(output, playing):
                del self._playing[string]
        self._ending = [playing for playing in self._ending if not self._add(output, playing)]
        return np.tanh(VOLUME * output * 2)  # rounds off peaks that are too loud

    def _cut(self, string, delay):
        """Fade out what a string is playing, `delay` samples from now."""
        if string not in self._playing:
            return
        sound, position = self._playing.pop(string)
        end = position + delay
        if end <= 0:  # it hasn't started yet
            return
        fade = int(FADE_SECONDS * self.rate)
        rest = sound[: end + fade].copy()
        tail = rest[end:]
        tail *= np.linspace(1, 0, len(tail), dtype=np.float32)
        self._ending.append([rest, position])

    @staticmethod
    def _add(output, playing):
        """Add a sound to the output. Returns whether it has finished."""
        sound, position = playing
        start = max(-position, 0)
        piece = sound[max(position, 0) : max(position + len(output), 0)]
        output[start : start + len(piece)] += piece
        playing[1] = position + len(output)
        return playing[1] >= len(sound)


@dataclass
class Speaker:
    number: int
    name: str
    rate: int  # samples per second


def list_speakers() -> list[Speaker]:
    """The sound outputs, with the one that Windows uses first."""
    import sounddevice

    apis = sounddevice.query_hostapis()
    # On Windows every output is listed once per sound system; WASAPI has the shortest delay.
    api = next((api for api in apis if "WASAPI" in api["name"]), apis[sounddevice.default.hostapi])
    default = api["default_output_device"]
    speakers = [
        Speaker(number, device["name"], int(device["default_samplerate"]))
        for number in api["devices"]
        if (device := sounddevice.query_devices(number))["max_output_channels"] >= 2
    ]
    return sorted(speakers, key=lambda speaker: speaker.number != default)


def choose_speaker(speakers, name="") -> Speaker:
    """The first output whose name contains `name`."""
    for speaker in speakers:
        if name.lower() in speaker.name.lower():
            return speaker
    names = "".join(f"\n  {speaker.name}" for speaker in speakers)
    raise ValueError(f'no output is called "{name}". Your outputs:{names or " none"}')


def play(guitar, speaker):
    """Start playing a guitar. Close the returned stream to stop."""
    import sounddevice

    def fill(output, count, _time, _status):
        output[:] = guitar.mix(count)[:, None]

    stream = sounddevice.OutputStream(
        samplerate=guitar.rate, device=speaker.number, channels=2, latency="low", callback=fill
    )
    stream.start()
    return stream
