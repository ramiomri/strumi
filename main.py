"""Draw shapes in the air, in front of your webcam."""

import cv2
import numpy as np

import webcam
from air_drawing import AirDrawing

SHAPE_COLOR = (80, 220, 80)  # BGR
STROKE_COLOR = (0, 230, 255)


class DrawingApp:
    """Shows the webcam with a skeleton on each hand, and lets you draw shapes in the air.

    Pinch your thumb and index finger to draw, and let go to finish the shape.
    Wipe back and forth with an open hand to erase.
    Press Z to undo, C to clear, and Q or Esc to quit."""

    title = "Air drawing (Q to quit)"
    help = "Pinch: draw   Wipe with open hand: erase   Z undo   C clear   Q quit"

    def __init__(self):
        self.drawing = AirDrawing()

    def update(self, view, hands):
        self.drawing.update({hand.side: webcam.to_pixels(hand, view) for hand in hands})

    def press(self, key):
        if key == "z":
            self.drawing.undo()
        elif key == "c":
            self.drawing.clear()

    def draw(self, view):
        if self.drawing.cloths:
            see_through = view.copy()
            for (x, y), radius in self.drawing.cloths.values():
                cv2.circle(see_through, (int(x), int(y)), int(radius), webcam.WHITE, -1, cv2.LINE_AA)
            cv2.addWeighted(see_through, 0.4, view, 0.6, 0, view)
        for shape in self.drawing.shapes:
            draw_path(view, shape.outline, shape.closed, SHAPE_COLOR)
        for stroke in self.drawing.strokes.values():
            draw_path(view, stroke, False, STROKE_COLOR)
            cv2.circle(view, np.int32(np.round(stroke[-1])).tolist(), 10, STROKE_COLOR, 2, cv2.LINE_AA)


def draw_path(frame, points, closed, color):
    cv2.polylines(frame, [np.int32(np.round(points))], closed, color, 4, cv2.LINE_AA)


if __name__ == "__main__":
    webcam.start(DrawingApp(), webcam.make_parser(DrawingApp.__doc__).parse_args().camera)
