# strumi

Detects your hands through the webcam, draws their 21 points live, and shows
whether each one is your left or right hand. Pinch your fingers to draw shapes in
the air, and wipe with an open hand to erase them. Or play an air guitar. Everything runs on your computer;
no video is saved or sent anywhere.

## Set up (once)

You need a webcam, [Git](https://git-scm.com) and [Python](https://www.python.org)
(tested with Python 3.14 on Windows 11).

```powershell
git clone https://github.com/ramiomri/strumi.git
cd strumi
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The hand model is in `models/hand_landmarker.task`. If it goes missing,
[download it from Google](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
and put it back there.

## Run

```powershell
.venv\Scripts\python main.py
```

Press **Q** or **Esc** to quit.

### Draw shapes in the air

1. Touch your thumb and index fingertips together, and hold still for a moment, to
   start drawing.
2. Keep them together and move your hand.
3. Open your fingers to finish.

A rough line, circle, oval, triangle or rectangle turns into a clean one. Anything
else stays as you drew it. Both hands can draw. Shapes are not saved when you quit.

To erase, open your hand flat and wipe quickly from side to side, like cleaning a
window with a cloth. Erasing starts on the second change of direction, when a white
circle appears, and removes only what the circle touches. Close your hand or hold it
still to stop.

Press **Z** to undo the last shape, wipe or clear, or **C** to clear everything.

If drawing starts or stops at the wrong time, adjust `START_PINCH` and `STOP_PINCH`
in `pinching.py`. If your shapes aren't recognized, raise `MAX_ERROR` in `shapes.py`.

### Play the air guitar

```powershell
.venv\Scripts\python guitar.py
```

Your left hand chooses the chord, on the left half of the picture:

| Sign | Chord |
|---|---|
| 1 finger | C |
| 2 fingers | G |
| 3 fingers | Am |
| 4 fingers, thumb folded | F |
| Open hand, thumb out | Em |
| Fist | mute |

Move your right hand up or down across the strings on the right half to strum. Faster
is louder, and moving slowly plucks the strings one by one. Many songs use only
C, G, Am and F. Add `--left-handed` to swap the sides.

If you hear nothing, test the sound without the camera:

```powershell
.venv\Scripts\python guitar.py --test-sound
```

It also lists your other sound outputs. Choose one with, for example, `--speaker Realtek`.
Wired headphones or speakers are best: Bluetooth adds a noticeable delay.

To change the chords, edit `CHORDS` and `FingerSigns` in `chords.py`.

### Change the video size

Drag a corner of the window, or maximize it, to make the picture bigger. To ask the
camera for more detail, change `WIDTH, HEIGHT` in `webcam.py`, for example to
`1920, 1080`. If the FPS number drops too low, go back to `1280, 720`.

The FPS can't be higher than what your camera sends, which is 30 for most webcams.
Many webcams send fewer pictures in a dim room. The app then shortens the exposure to
keep the video fast, which makes the picture darker, so turn on a light if you can.

### Choose a camera

If you have several cameras and the wrong one opens, choose another by number:

```powershell
.venv\Scripts\python main.py --camera 1
```

Numbers start at 0 (the default) and can change when you plug in or unplug a camera.

## Test

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -v
```

The tests don't use your webcam. The first run downloads a test photo from Google;
without internet, the tests that need it are skipped.

## Files

- `hand_detector.py`: finds hands in an image. Build new features on this.
- `pinching.py` and `wiping.py`: spot the two gestures.
- `air_drawing.py`: turns gestures into shapes, and keeps them.
- `shapes.py`: turns rough strokes into clean shapes.
- `main.py`: the drawing app.
- `guitar.py`: the air guitar. `chords.py` chooses chords, `strumming.py` spots strums,
  and `sound.py` computes the guitar sounds.
- `webcam.py`: the camera and window that both apps share.
- `tests/`: automated tests for all of these.
