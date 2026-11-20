"""
Chart region detection on a page image.

The detector is a single-class chart detection model (PP-YOLOE+_s
architecture), resources/chart_finder.onnx, with the detection postprocess
embedded in the ONNX graph.  It runs on CPU through ONNX Runtime.

Raw model boxes are post-processed using the image alone: near duplicates are
merged and charts sitting side by side are split along their shared edge.  The
boxes are not snapped to page content.
"""

import math
import numbers
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _images

MODEL_PATH = Path(__file__).resolve().parent / 'resources' / 'chart_finder.onnx'

INPUT_SIZE = 640            # the model input is fixed at 640x640
RENDER_LONG_SIDE = 1024     # page raster long side, before the resize to INPUT_SIZE
MAX_DETECTIONS = 100
CHART_CLASS_ID = 0

# Refinement thresholds.  These are tuned against the detector's own box
# statistics and are not exposed as parameters, because moving one in isolation
# invalidates the rest.
_CONTAIN_OVERLAP = 0.90         # min-area overlap that reads as "one contains the other"
_DUPLICATE_IOU = 0.55
_PARTIAL_OVERLAP_MIN = 0.05
_PEER_AXIS_OVERLAP = 0.50       # row/column alignment required before splitting a pair
_MIN_RETAINED_AREA = 0.50       # a split may not shrink a box below this fraction
_CONFLICT_OVERLAP = 0.15        # of a contained pair, keep the smaller box only when
_CONFLICT_MARGIN = 0.05         # the larger one also conflicts with a third box

_session_cache = None
_session_lock = threading.Lock()


@dataclass(frozen=True)
class ChartRegion:
    """
    One detected chart.

    bbox  : (x0, y0, x1, y1) in pixels of the image passed to detect_charts,
            origin at the top left, clipped to the image.
    score : detection score in [0, 1].
    """
    bbox: tuple[float, float, float, float]
    score: float


def detect_charts(image, *, threshold=0.5):
    """
    Detect chart regions on an upright page image.

    Parameters
    ----------
    image     : PIL.Image.Image, str or os.PathLike path, or numpy.ndarray of
                dtype uint8 with shape (H, W, 3) (RGB) or (H, W) (gray).
                Transparency is composited on white.  The detector was trained
                on pages rendered with the long side at 1024 px; other sizes
                are resampled to that size first.
    threshold : minimum detection score, a number in [0, 1].

    Returns
    -------
    list of ChartRegion, sorted by score in descending order.  Empty when no
    chart is found.
    """
    threshold = _check_threshold(threshold)
    picture = _images.to_rgb(image)
    width, height = picture.size
    detection = _fit_long_side(picture)
    session = _session()
    boxes, scores = _detect(np.asarray(detection), session, threshold)
    if not boxes:
        return []
    boxes, scores = _deduplicate(boxes, scores)
    scale_x = width / detection.width
    scale_y = height / detection.height
    regions = []
    for box, score in zip(boxes, scores):
        x0 = round(min(width, max(0.0, box[0] * scale_x)), 2)
        y0 = round(min(height, max(0.0, box[1] * scale_y)), 2)
        x1 = round(min(width, max(0.0, box[2] * scale_x)), 2)
        y1 = round(min(height, max(0.0, box[3] * scale_y)), 2)
        regions.append(ChartRegion(bbox=(x0, y0, x1, y1), score=float(score)))
    regions.sort(key=lambda region: region.score, reverse=True)
    return regions


def _check_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError('threshold must be a number in [0, 1]')
    value = float(threshold)
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError('threshold must be in [0, 1]')
    return value


def _fit_long_side(picture):
    """Resample so that the long side is RENDER_LONG_SIDE, keeping the aspect ratio."""
    from PIL import Image

    width, height = picture.size
    long_side = max(width, height)
    if long_side == RENDER_LONG_SIDE:
        return picture
    scale = RENDER_LONG_SIDE / long_side
    size = (RENDER_LONG_SIDE if width == long_side else max(1, round(width * scale)),
            RENDER_LONG_SIDE if height == long_side else max(1, round(height * scale)))
    return picture.resize(size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------- runtime ----

def _session():
    """Return the process-wide CPU InferenceSession, creating it on first use."""
    global _session_cache
    with _session_lock:
        if _session_cache is None:
            _session_cache = _build_session(str(MODEL_PATH))
        return _session_cache


def _make_session(model_path, providers=None):
    """
    Create an ort.InferenceSession with the CPU memory arena disabled.

    With the arena enabled, ONNX Runtime retains its peak allocation for the
    life of the process; a long-lived process that sees pages of different
    sizes would keep growing.
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    return ort.InferenceSession(model_path, sess_options=so, providers=providers)


def _build_session(path):
    """Create the CPU session and check the model's input signature."""
    session = _make_session(path, providers=['CPUExecutionProvider'])
    inputs = {item.name: item.shape for item in session.get_inputs()}
    if set(inputs) != {'image', 'scale_factor'}:
        raise RuntimeError(f'unexpected chart finder inputs: {sorted(inputs)}')
    if list(inputs['image'][1:]) != [3, INPUT_SIZE, INPUT_SIZE]:
        raise RuntimeError(f'chart finder input shape {inputs["image"]} is not'
                           f' 3x{INPUT_SIZE}x{INPUT_SIZE}')
    return session


def _is_empty_result_error(exc):
    """True for the error the exported graph raises when it detects nothing."""
    module = type(exc).__module__ or ''
    message = str(exc)
    return (module.startswith('onnxruntime')
            and 'Gather' in message
            and 'axis 0 is not in valid range' in message)


# ------------------------------------------------------------- inference ----

def _detect(raster, session, threshold):
    """Run the model over an RGB raster and return raster-pixel boxes."""
    tensor, scale_factor = _tensor(raster)
    try:
        rows, counts = session.run(None, {'image': tensor,
                                          'scale_factor': scale_factor})
    except Exception as exc:
        # The exported NMS subgraph gathers from an empty tensor when the model
        # detects nothing at all.  Read that as "no charts on this page".
        if not _is_empty_result_error(exc):
            raise
        rows = np.empty((0, 6), dtype=np.float32)
        counts = np.array([0], dtype=np.int32)

    height, width = raster.shape[:2]
    count = min(int(np.asarray(counts).reshape(-1)[0]), len(rows))
    boxes = []
    scores = []
    for row in sorted(rows[:count].tolist(), key=lambda item: float(item[1]),
                      reverse=True):
        if len(boxes) >= MAX_DETECTIONS:
            break
        if int(row[0]) != CHART_CLASS_ID or float(row[1]) < threshold:
            continue
        box = _image_box(row[2:6], width, height)
        if box:
            boxes.append(box)
            scores.append(round(float(row[1]), 6))
    return boxes, scores


def _tensor(raster):
    """
    Return (tensor, scale_factor) for an (H, W, 3) uint8 raster.

    The raster is squashed - without preserving the aspect ratio - into the
    model's square input, which is how the model was trained.  `scale_factor`
    tells the in-graph postprocess how to map predictions back to raster
    pixels.
    """
    resized = _resize_cubic(raster, INPUT_SIZE, INPUT_SIZE)
    tensor = resized.astype(np.float32)
    tensor /= 255.0
    tensor = tensor.transpose(2, 0, 1)[None]
    scale_factor = np.array([[float(INPUT_SIZE) / raster.shape[0],
                              float(INPUT_SIZE) / raster.shape[1]]],
                            dtype=np.float32)
    return np.ascontiguousarray(tensor), scale_factor


def _cubic_taps(src_len, dst_len):
    """Return the four source indices and weights per output position."""
    a = -0.75  # the cubic parameter OpenCV uses
    centres = (np.arange(dst_len, dtype=np.float64) + 0.5) * (src_len / dst_len) - 0.5
    base = np.floor(centres).astype(np.int64)
    t = (centres - base)[:, None]
    first = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
    second = ((a + 2) * t - (a + 3)) * t * t + 1
    third = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
    weights = np.concatenate([first, second, third,
                              1.0 - first - second - third], axis=1)
    taps = np.clip(base[:, None] + np.arange(-1, 3)[None, :], 0, src_len - 1)
    return taps, weights.astype(np.float32)


def _resize_cubic(image, width, height):
    """
    Bicubic resize matching cv2.resize(..., INTER_CUBIC) to within one level.

    The detector is sensitive to the resampling kernel: bilinear resizing moves
    boxes far enough to change which regions are reported, so the cubic kernel
    is reproduced here rather than substituted.  Doing it in numpy keeps the
    dependency list as it is - opencv is not required anywhere else.
    """
    src_height, src_width, channels = image.shape
    x_taps, x_weights = _cubic_taps(src_width, width)
    y_taps, y_weights = _cubic_taps(src_height, height)
    rows = image.astype(np.float32)
    # Vertical first: it shrinks the row count before the costlier column pass.
    vertical = np.zeros((height, src_width, channels), dtype=np.float32)
    for tap in range(4):
        vertical += rows[y_taps[:, tap], :, :] * y_weights[:, tap, None, None]
    out = np.zeros((height, width, channels), dtype=np.float32)
    for tap in range(4):
        out += vertical[:, x_taps[:, tap], :] * x_weights[:, tap, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _image_box(box, width, height):
    """Clip one raster-pixel box to the raster bounds."""
    x0, y0, x1, y1 = (float(value) for value in box)
    x0 = max(0.0, min(width, x0))
    y0 = max(0.0, min(height, y0))
    x1 = max(0.0, min(width, x1))
    y1 = max(0.0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return []
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


# ------------------------------------------------------------- refinement ----

def _deduplicate(boxes, scores):
    """
    Collapse detections that describe the same chart.

    Repeatedly take the most strongly overlapping pair and keep one box of it.
    The larger box wins, unless it also overlaps a third box appreciably more
    than the smaller one does, which marks it as a region spanning two charts.
    """
    current = [list(box) for box in boxes]
    current_scores = list(scores)
    while True:
        match = None
        best = 0.0
        for left in range(len(current)):
            for right in range(left + 1, len(current)):
                relation = max(
                    _minimum_overlap(current[left], current[right]) / _CONTAIN_OVERLAP,
                    _iou(current[left], current[right]) / _DUPLICATE_IOU)
                if relation >= 1.0 and relation > best:
                    match = (left, right)
                    best = relation
        if match is None:
            break
        left, right = match
        small, large = ((left, right)
                        if _area(current[left]) <= _area(current[right])
                        else (right, left))
        small_conflict = _other_conflict(current[small], current, {left, right})
        large_conflict = _other_conflict(current[large], current, {left, right})
        chosen = (small
                  if large_conflict >= _CONFLICT_OVERLAP
                  and small_conflict + _CONFLICT_MARGIN < large_conflict
                  else large)
        kept = list(current[chosen])
        kept_score = max(current_scores[left], current_scores[right])
        for index in sorted((left, right), reverse=True):
            del current[index]
            del current_scores[index]
        current.append(kept)
        current_scores.append(kept_score)
    return _cut_overlaps(current), current_scores


def _cut_overlaps(boxes):
    """
    Split pairs that overlap partially but are aligned as neighbours.

    Two charts in the same row - or the same column - whose boxes bleed into
    each other are cut apart along the middle of their intersection.  A cut is
    skipped when it would take either box below _MIN_RETAINED_AREA.
    """
    output = [list(box) for box in boxes]
    for left_index in range(len(output)):
        for right_index in range(left_index + 1, len(output)):
            left_box = output[left_index]
            right_box = output[right_index]
            intersection = _intersection_box(left_box, right_box)
            overlap = _minimum_overlap(left_box, right_box)
            if (intersection is None
                    or overlap < _PARTIAL_OVERLAP_MIN
                    or overlap >= _CONTAIN_OVERLAP):
                continue
            # axis 0 cuts a left/right pair, axis 1 cuts a top/bottom pair; the
            # pair must line up on the other axis to count as neighbours.
            split = None
            for axis in (0, 1):
                other = 1 - axis
                extent = min(left_box[other + 2] - left_box[other],
                             right_box[other + 2] - right_box[other])
                peers = _interval_overlap(
                    left_box[other], left_box[other + 2],
                    right_box[other], right_box[other + 2]) / max(extent, 1.0)
                if peers < _PEER_AXIS_OVERLAP:
                    continue
                first, second = ((left_index, right_index)
                                 if left_box[axis] + left_box[axis + 2]
                                 <= right_box[axis] + right_box[axis + 2]
                                 else (right_index, left_index))
                boundary = (intersection[axis] + intersection[axis + 2]) / 2.0
                near, far = list(output[first]), list(output[second])
                near[axis + 2] = boundary
                far[axis] = boundary
                split = (first, second, near, far)
                break
            if split is None:
                continue
            first, second, near, far = split
            if (_area(near) < _area(output[first]) * _MIN_RETAINED_AREA
                    or _area(far) < _area(output[second]) * _MIN_RETAINED_AREA):
                continue
            output[first], output[second] = near, far
    return output


# --------------------------------------------------------------- geometry ----

def _iou(box1, box2):
    # box: [x1, y1, x2, y2]
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection_box(first, second):
    box = [max(first[0], second[0]), max(first[1], second[1]),
           min(first[2], second[2]), min(first[3], second[3])]
    return box if _area(box) > 0 else None


def _intersection_area(first, second):
    box = _intersection_box(first, second)
    return _area(box) if box is not None else 0.0


def _minimum_overlap(first, second):
    """Intersection as a fraction of the smaller box."""
    return _intersection_area(first, second) / max(
        min(_area(first), _area(second)), 1.0)


def _interval_overlap(first0, first1, second0, second1):
    return max(0.0, min(first1, second1) - max(first0, second0))


def _other_conflict(box, boxes, skip):
    """Strongest overlap of `box` with any box outside `skip`."""
    return max((_minimum_overlap(box, other) for index, other in enumerate(boxes)
                if index not in skip), default=0.0)
