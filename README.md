# strumi

Detects your hands through the webcam, draws their 21 points live, and shows
whether each one is your left or right hand. Everything runs on your computer;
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
- `main.py`: the webcam window and the drawing.
- `tests/`: automated tests for both.
