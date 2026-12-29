"""Shows the webcam with a skeleton drawn on each hand. Press Q or Esc to quit."""

import argparse
import sys
import time

import cv2

from hand_detector import CONNECTIONS, HandDetector

WINDOW = "Hand detector (Q to quit)"
COLORS = {"Left": (255, 160, 0), "Right": (0, 140, 255)}  # BGR
WHITE = (255, 255, 255)


def draw_hand(frame, hand):
    """Draw one hand on a frame that has already been mirrored."""
    height, width = frame.shape[:2]
    color = COLORS[hand.side]
    pixels = [(int((1 - x) * width), int(y * height)) for x, y, _ in hand.points]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera number (default: 0)")
    args = parser.parse_args()

    # DirectShow usually opens webcams much faster than the Windows default.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    try:
        if not camera.isOpened():
            sys.exit(
                f"Could not open camera {args.camera}. Close other apps that use it, check "
                "Windows Settings > Privacy & security > Camera, or try --camera 1."
            )
        with HandDetector() as detector:
            run(camera, detector)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run(camera, detector):
    fps = 0.0
    previous = time.perf_counter()
    while True:
        ok, frame = camera.read()
        if not ok:
            sys.exit("The camera stopped sending pictures.")

        hands = detector.detect(frame)
        view = cv2.flip(frame, 1)  # mirror it, so it feels natural to look at
        for hand in hands:
            draw_hand(view, hand)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - previous, 1e-6)
        previous = now
        draw_text(view, f"Hands: {len(hands)}   FPS: {fps:.0f}", (10, 30))

        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        if key in (ord("q"), ord("Q"), 27) or closed:
            break


if __name__ == "__main__":
    main()
