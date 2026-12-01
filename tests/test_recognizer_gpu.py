import pytest


def _gpu_available():
    try:
        import torch
        import transformers  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    mps = getattr(torch.backends, "mps", None)
    return torch.cuda.is_available() or (mps is not None and mps.is_available())


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gpu_available(),
                       reason="needs PyTorch, Transformers and a CUDA or Apple GPU"),
]


def test_bar_chart_crop(expected, data_dir):
    from pymupdf_chart import chart_to_table

    case = expected["bar_chart"]
    table = chart_to_table(data_dir / case["crop_image"])
    assert table.raw == case["raw"]
    assert table.rows == (("Category", "Revenue"), ("Q1", "12"), ("Q2", "27"),
                          ("Q3", "18"), ("Q4", "35"))
    assert table.to_markdown() == case["markdown"]


def test_two_series_crop_shape(expected, data_dir):
    # Single values of this chart differ between GPU kinds and dtypes, so only
    # the shape and the labels are checked.
    from pymupdf_chart import chart_to_table

    table = chart_to_table(data_dir / expected["two_series"]["crop_image"])
    assert table.rows[0] == ("Category", "North", "South")
    assert [row[0] for row in table.rows[1:]] == ["Q1", "Q2", "Q3", "Q4"]
    assert all(len(row) == 3 for row in table.rows)
