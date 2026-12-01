"""
Chart detection and chart-to-table extraction for use with PyMuPDF.

detect_charts(image)  finds chart regions on a page image (CPU, ONNX Runtime).
chart_to_table(image) reads the data table behind one chart image (CUDA or
                      Apple GPU, optional dependencies from the "table" extra).
"""

__version__ = "0.1.0"

from ._detector import ChartRegion, detect_charts
from ._postprocess import ChartTable
from ._recognizer import chart_to_table

__all__ = ["ChartRegion", "ChartTable", "chart_to_table", "detect_charts"]
