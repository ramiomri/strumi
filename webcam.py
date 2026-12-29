"""The webcam window that every app here shares: camera, hand detection and drawing."""

import argparse
import inspect
import sys
import time

import cv2

from hand_detector import CONNECTIONS, HandDetector

# Video size to ask the camera for. It uses the closest size it supports.
WIDTH, HEIGHT = 1280, 720
# In dim light many cameras send fewer pictures, to make each one brighter. Below this
# many per second, use a fixed, shorter exposure instead: 2^-5 = 1/32 second.
SLOW_FPS = 25
SHORT_EXPOSURE = -5
COLORS = {"Left": (255, 160, 0), "Right": (0, 140, 255)}  # BGR
WHITE = (255, 255, 255)


def to_pixels(hand, frame):
    """The hand's points as pixels in a frame that has already been mirrored."""
    height, width = frame.shape[:2]
    return [(int((1 - x) * width), int(y * height)) for x, y, _ in hand.points]


def draw_hand(frame, hand):
    """Draw one hand on a frame that has already been mirrored."""
    color = COLORS[hand.side]
    pixels = to_pixels(hand, frame)
    for start, end in CONNECTIONS:
        cv2.line(frame, pixels[start], pixels[end], color, 3, cv2.LINE_AA)
    for pixel in pixels:
        cv2.circle(frame, pixel, 5, WHITE, -1, cv2.LINE_AA)
    left = min(x for x, _ in pixels)
    top = min(y for _, y in pixels)
    draw_text(frame, f"{hand.side} {hand.score:.0%}", (max(left, 5), max(top - 15, 60)), color)


def draw_text(frame, text, position, color=WHITE):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def start(app, camera_number=0, detector_class=HandDetector):
    """Open the camera and run an app until the user quits. An app has:

    title, help        texts to show
    update(view, hands)  called for every picture, before anything is drawn on it
    draw(view)         draws on top of the picture and the hands
    press(key)         called with the letter of a pressed key, in lower case
    """
    # DirectShow usually opens webcams much faster than the Windows default.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(camera_number, backend)
    try:
        if not camera.isOpened():
            sys.exit(
                f"Could not open camera {camera_number}. Close other apps that use it, check "
                "Windows Settings > Privacy & security > Camera, or try --camera 1."
            )
        set_up_camera(camera)
        cv2.namedWindow(app.title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # resizable
        cv2.resizeWindow(app.title, WIDTH, HEIGHT)
        with detector_class() as detector:
            run(camera, detector, app)
    finally:
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # so other apps don't get a dark picture
        camera.release()
        cv2.destroyAllWindows()


def make_parser(description):
    parser = argparse.ArgumentParser(
        description=inspect.cleandoc(description), formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--camera", type=int, default=0, help="camera number (default: 0)")
    return parser


def set_up_camera(camera):
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    # Compressed video, because USB is too slow for raw HD video: 5 FPS on a Brio 100.
    # This must come last, because changing the size or FPS switches back to raw video.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    # The exposure numbers mean something else on other systems than Windows.
    if sys.platform == "win32" and measure_fps(camera) < SLOW_FPS:
        camera.set(cv2.CAP_PROP_EXPOSURE, SHORT_EXPOSURE)


def measure_fps(camera, frames=12):
    for _ in range(frames):  # give the automatic exposure time to adjust
        camera.read()
    start = time.perf_counter()
    for _ in range(frames):
        camera.read()
    return frames / max(time.perf_counter() - start, 1e-6)


def run(camera, detector, app):
    fps = 0.0
    previous = time.perf_counter()
    while True:
        ok, frame = camera.read()
        if not ok:
            sys.exit("The camera stopped sending pictures.")

        hands = detector.detect(frame)
        view = cv2.flip(frame, 1)  # mirror it, so it feels natural to look at
        app.update(view, hands)
        draw_text(view, app.help, (10, view.shape[0] - 15))
        for hand in hands:
            draw_hand(view, hand)
        app.draw(view)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - previous, 1e-6)
        previous = now
        draw_text(view, f"Hands: {len(hands)}   FPS: {fps:.0f}", (10, 30))

        cv2.imshow(app.title, view)
        key = cv2.waitKey(1) & 0xFF
        closed = cv2.getWindowProperty(app.title, cv2.WND_PROP_VISIBLE) < 1
        if key in (ord("q"), ord("Q"), 27) or closed:
            break
        app.press(chr(key).lower())
