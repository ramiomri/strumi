# strumi

Detects your hands through the webcam, draws their 21 points live, and shows
whether each one is your left or right hand. Everything runs on your computer;
no video is saved or sent anywhere.

## Set up (once)

```powershell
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

Press **Q** or **Esc** to quit. If you have several cameras, add `--camera 1`.

## Files

- `hand_detector.py`: finds hands in an image. Build new features on this.
- `main.py`: the webcam window and the drawing.
