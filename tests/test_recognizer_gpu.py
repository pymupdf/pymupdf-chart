import pytest


def _cuda_available():
    try:
        import torch
        import transformers  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _cuda_available(),
                       reason="needs PyTorch, Transformers and a CUDA GPU"),
]


def test_bar_chart_crop(expected, data_dir):
    from pymupdf_chart import chart_to_table

    case = expected["bar_chart"]
    table = chart_to_table(data_dir / case["crop_image"])
    assert table.raw == case["raw"]
    assert table.rows == (("Category", "Revenue"), ("Q1", "12"), ("Q2", "27"),
                          ("Q3", "18"), ("Q4", "35"))
    assert table.to_markdown() == case["markdown"]
