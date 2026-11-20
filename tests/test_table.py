import numpy as np
import pytest
from PIL import Image

from pymupdf_chart import ChartTable, chart_to_table
from pymupdf_chart._postprocess import _table_from_raw, fix_header, pipe_normalize


def test_plain_model_output(expected):
    case = expected["bar_chart"]
    table = _table_from_raw(case["raw"])
    assert isinstance(table, ChartTable)
    assert table.raw == case["raw"]
    assert table.rows == (("Category", "Revenue"), ("Q1", "12"), ("Q2", "27"),
                          ("Q3", "18"), ("Q4", "35"))
    assert table.to_markdown() == case["markdown"]


def test_two_series_output(expected):
    case = expected["two_series"]
    table = _table_from_raw(case["raw"])
    assert table.rows[0] == ("Category", "North", "South")
    assert table.rows[1] == ("Q1", "10.2", "25")
    assert len(table.rows) == 5
    assert table.to_markdown() == case["markdown"]


def test_missing_corner_cell_is_restored():
    raw = "| North | South |\n| --- | --- |\n| Q1 | 10 | 20 |\n| Q2 | 30 | 40 |"
    assert fix_header(raw) == ("| | North | South |\n| | --- | --- |\n"
                               "| Q1 | 10 | 20 |\n| Q2 | 30 | 40 |")
    table = _table_from_raw(raw)
    assert table.rows == (("", "North", "South"), ("Q1", "10", "20"), ("Q2", "30", "40"))
    assert table.to_markdown() == ("|  | North | South |\n|  | --- | --- |\n"
                                   "| Q1 | 10 | 20 |\n| Q2 | 30 | 40 |")


def test_code_fence_and_separator_are_handled():
    table = _table_from_raw("```markdown\n| a | b |\n|---|---|\n| 1 | 2 |\n```")
    assert table.rows == (("a", "b"), ("1", "2"))
    assert table.to_markdown() == "| a | b |\n| --- | --- |\n| 1 | 2 |"


@pytest.mark.parametrize("raw", ["This chart shows revenue by quarter.", "", "  \n "])
def test_output_without_a_table(raw):
    table = _table_from_raw(raw)
    assert table.rows == ()
    assert table.raw == raw.strip()
    assert table.to_markdown() == ""


def test_pipe_normalize_keeps_prose():
    assert pipe_normalize("no table here") == "no table here"


def test_chart_table_is_frozen():
    table = _table_from_raw("a | b\n1 | 2")
    with pytest.raises(AttributeError):
        table.raw = "x"


@pytest.mark.parametrize("bad", [b"bytes", 42, None, [[0, 0], [0, 0]]])
def test_chart_to_table_rejects_unsupported_types(bad):
    with pytest.raises(TypeError):
        chart_to_table(bad)


@pytest.mark.parametrize("array", [
    np.zeros((10, 10), dtype=np.float32),
    np.zeros((10, 10, 4), dtype=np.uint8),
    np.zeros((10, 10, 3, 1), dtype=np.uint8),
])
def test_chart_to_table_rejects_unsupported_arrays(array):
    with pytest.raises(TypeError):
        chart_to_table(array)


@pytest.mark.parametrize("size", [(2400, 10), (10, 2400), (0, 10)])
def test_chart_to_table_rejects_bad_sizes(size):
    with pytest.raises(ValueError):
        chart_to_table(Image.new("RGB", size, "white"))


def test_chart_to_table_rejects_empty_array():
    with pytest.raises(ValueError):
        chart_to_table(np.zeros((0, 5, 3), dtype=np.uint8))
