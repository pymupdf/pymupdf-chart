import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pymupdf_chart import ChartRegion, detect_charts

BOX_TOLERANCE = 0.5
SCORE_TOLERANCE = 0.005


def _assert_matches(regions, case, scale=1.0, tolerance=BOX_TOLERANCE):
    assert len(regions) == len(case["boxes_px"])
    for region, box, score in zip(regions, case["boxes_px"], case["scores"]):
        assert isinstance(region, ChartRegion)
        assert len(region.bbox) == 4
        for actual, wanted in zip(region.bbox, box):
            assert abs(actual - wanted * scale) <= tolerance, (region.bbox, box)
        assert abs(region.score - score) <= SCORE_TOLERANCE


@pytest.mark.parametrize("name", ["bar_chart", "two_series"])
def test_golden_boxes(name, expected, data_dir):
    case = expected[name]
    regions = detect_charts(data_dir / case["page_image"])
    _assert_matches(regions, case)


@pytest.mark.parametrize("kind", ["str", "pathlike", "pil", "array", "gray", "rgba"])
def test_input_types(kind, expected, data_dir):
    case = expected["bar_chart"]
    path = data_dir / case["page_image"]
    with Image.open(path) as opened:
        picture = opened.convert("RGB")
    if kind == "str":
        image = str(path)
    elif kind == "pathlike":
        image = Path(path)
        assert isinstance(image, os.PathLike)
    elif kind == "pil":
        image = picture
    elif kind == "array":
        image = np.asarray(picture).copy()
    elif kind == "gray":
        image = np.asarray(picture.convert("L")).copy()
    else:
        image = picture.convert("RGBA")
    before = image.copy() if hasattr(image, "copy") else None
    regions = detect_charts(image)
    if kind == "gray":
        # Gray input changes the pixels, so only check that the chart is found.
        assert len(regions) == 1
        assert abs(regions[0].bbox[0] - case["boxes_px"][0][0]) < 8
    else:
        _assert_matches(regions, case)
    if isinstance(image, np.ndarray):
        assert np.array_equal(image, before)
    elif isinstance(image, Image.Image):
        assert image.mode == before.mode and image.tobytes() == before.tobytes()


def test_transparency_is_composited_on_white(expected, data_dir):
    case = expected["bar_chart"]
    with Image.open(data_dir / case["page_image"]) as opened:
        picture = opened.convert("RGBA")
    # Make the white background fully transparent with black colour values:
    # compositing on white restores the original page.
    pixels = np.asarray(picture).copy()
    white = (pixels[:, :, :3] == 255).all(axis=2)
    pixels[white] = (0, 0, 0, 0)
    regions = detect_charts(Image.fromarray(pixels))
    _assert_matches(regions, case)


def test_blank_page_has_no_charts():
    assert detect_charts(Image.new("RGB", (724, 1024), "white")) == []


def test_other_sizes_are_resampled(expected, data_dir):
    case = expected["bar_chart"]
    with Image.open(data_dir / case["page_image"]) as opened:
        large = opened.convert("RGB").resize((opened.width * 2, opened.height * 2),
                                             Image.Resampling.LANCZOS)
    regions = detect_charts(large)
    _assert_matches(regions, case, scale=2.0, tolerance=8.0)
    for value, limit in zip(regions[0].bbox, (large.width, large.height) * 2):
        assert 0 <= value <= limit


def test_results_are_sorted_and_frozen(expected, data_dir):
    regions = detect_charts(data_dir / expected["bar_chart"]["page_image"], threshold=0.0)
    scores = [region.score for region in regions]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(AttributeError):
        regions[0].score = 1.0


def test_threshold_filters(expected, data_dir):
    path = data_dir / expected["bar_chart"]["page_image"]
    assert detect_charts(path, threshold=1.0) == []
    assert len(detect_charts(path, threshold=0.9)) == 1


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan"), "0.5", None, True])
def test_threshold_validation(threshold):
    with pytest.raises(ValueError):
        detect_charts(Image.new("RGB", (10, 10), "white"), threshold=threshold)


@pytest.mark.parametrize("bad", [b"bytes", 42, None, [[0]]])
def test_unsupported_types(bad):
    with pytest.raises(TypeError):
        detect_charts(bad)


@pytest.mark.parametrize("array", [
    np.zeros((10, 10), dtype=np.int64),
    np.zeros((10, 10, 4), dtype=np.uint8),
    np.zeros((10, 10, 1), dtype=np.uint8),
])
def test_unsupported_arrays(array):
    with pytest.raises(TypeError):
        detect_charts(array)


def test_empty_image():
    with pytest.raises(ValueError):
        detect_charts(Image.new("RGB", (0, 10)))
