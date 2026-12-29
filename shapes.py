"""Turns a rough hand-drawn stroke into a clean line, circle, oval, triangle or rectangle."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

# How far a stroke may stray from a clean shape and still count as that shape, on
# average and at its worst point, as a fraction of the shape's size. Higher accepts
# messier drawings.
MAX_ERROR = 0.075
MAX_WORST_ERROR = 0.22

# Hand-drawn circles are rarely perfectly round. An oval at least this wide for its
# length (1 = perfectly round) becomes a circle.
CIRCLE_ROUNDNESS = 0.7

MIN_PIECE = 15  # pixels; shorter leftovers disappear when erasing


@dataclass(eq=False)
class Shape:
    kind: str  # "line", "circle", "oval", "triangle", "rectangle" or "freehand"
    outline: np.ndarray  # (x, y) points in pixels, joined up in order
    closed: bool  # whether the last point joins back to the first


def recognize(stroke) -> Shape:
    """Find the clean shape that fits a stroke best. A stroke that fits none of
    them is kept as it was drawn, as "freehand"."""
    points = _resample(np.asarray(stroke, dtype=np.float32), 96)
    freehand = Shape("freehand", points, closed=False)

    if _is_line(points):
        return Shape("line", points[[0, -1]], closed=False)

    length = _length(points)
    gap = math.dist(points[0], points[-1])
    size = math.sqrt(cv2.contourArea(cv2.convexHull(points)))
    if gap > 0.15 * length or size == 0:
        return freehand

    center, axes, tilt = cv2.fitEllipse(points)
    candidates = [
        ("oval", _ellipse(center, axes, tilt)),
        ("triangle", _fit_polygon(points, _enclosing_triangle(points))),
        ("rectangle", _fit_polygon(points, _enclosing_rectangle(points))),
    ]
    error, kind, outline = min(
        ((_error(points, outline) / size, kind, outline) for kind, outline in candidates),
        key=lambda candidate: candidate[0],
    )
    # Going round twice, or scribbling, gives a stroke much longer than the outline.
    laps = (length + gap) / _length(outline, closed=True)
    worst = _distances(points, outline).max() / size
    if error > MAX_ERROR or worst > MAX_WORST_ERROR or not 0.7 < laps < 1.4:
        return freehand
    if kind == "oval" and min(axes) >= CIRCLE_ROUNDNESS * max(axes):
        diameter = sum(axes) / 2
        return Shape("circle", _ellipse(center, (diameter, diameter), 0), closed=True)
    return Shape(kind, outline, closed=True)


def erase(shape, path, radius) -> list[Shape]:
    """Rub out the parts of a shape within `radius` of a path, and return what is left:
    the same shape if it wasn't touched, or else its remaining pieces."""
    outline = np.asarray(shape.outline, dtype=np.float32)
    if shape.closed:
        outline = np.vstack([outline, outline[:1]])
    points = _resample(outline, max(2, int(_length(outline) / 4)))
    erased = _distance_to_path(points, np.asarray(path, dtype=np.float32)) <= radius
    if not erased.any():
        return [shape]
    if shape.closed:  # start at a gap, so no piece is cut in two at the first point
        points, erased = points[:-1], erased[:-1]
        shift = -int(erased.argmax())
        points, erased = np.roll(points, shift, axis=0), np.roll(erased, shift)
    cuts = np.flatnonzero(np.diff(erased)) + 1
    pieces = zip(np.split(points, cuts), np.split(erased, cuts))
    return [
        Shape("freehand", piece, closed=False)
        for piece, gone in pieces
        if not gone[0] and _length(piece) >= MIN_PIECE
    ]


def _distance_to_path(points, path):
    starts, ends = (path[:-1], path[1:]) if len(path) > 1 else (path, path)
    steps = ends - starts
    offsets = points[:, None] - starts
    along = (offsets * steps).sum(axis=2) / np.maximum((steps**2).sum(axis=1), 1e-6)
    nearest = offsets - np.clip(along, 0, 1)[..., None] * steps
    return np.linalg.norm(nearest, axis=2).min(axis=1)


def _length(points, closed=False):
    return cv2.arcLength(np.asarray(points, dtype=np.float32), closed)


def _resample(points, count):
    """Space points evenly along the stroke, so slow parts don't count for more."""
    steps = np.hypot(*np.diff(points, axis=0).T)
    distance = np.concatenate([[0], np.cumsum(steps)])
    even = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(even, distance, axis) for axis in points.T]).astype(np.float32)


def _is_line(points):
    start, end = points[0], points[-1]
    chord = math.dist(start, end)
    if chord < 0.8 * _length(points):
        return False
    (dx, dy), offsets = (end - start) / chord, points - start
    return np.abs(offsets[:, 0] * dy - offsets[:, 1] * dx).max() < 0.12 * chord


def _distances(points, outline):
    """Distance from each point to a closed outline."""
    contour = outline.astype(np.float32).reshape(-1, 1, 2)
    return np.array([abs(cv2.pointPolygonTest(contour, (float(x), float(y)), True)) for x, y in points])


def _error(points, outline):
    return _distances(points, outline).mean()


def _ellipse(center, axes, tilt):
    angles, tilt = np.linspace(0, 2 * math.pi, 72, endpoint=False), math.radians(tilt)
    x, y = axes[0] / 2 * np.cos(angles), axes[1] / 2 * np.sin(angles)
    return np.column_stack(
        [
            center[0] + x * math.cos(tilt) - y * math.sin(tilt),
            center[1] + x * math.sin(tilt) + y * math.cos(tilt),
        ]
    )


def _enclosing_triangle(points):
    return cv2.minEnclosingTriangle(points.reshape(-1, 1, 2))[1].reshape(-1, 2)


def _enclosing_rectangle(points):
    tilt = (cv2.minAreaRect(points)[2] + 45) % 90 - 45
    if abs(tilt) < 10:  # nearly straight, so make it exactly straight
        (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
        return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    return cv2.boxPoints(cv2.minAreaRect(points))


def _fit_polygon(points, corners):
    """An enclosing polygon touches the wobbliest points, so it is a bit too big.
    Shrink it to the size that fits best."""
    center = corners.mean(axis=0)
    sizes = [center + (corners - center) * scale for scale in np.linspace(0.8, 1, 9)]
    return min(sizes, key=lambda outline: _error(points, outline))
