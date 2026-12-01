# pymupdf-chart

Chart detection and chart-to-table extraction for use with PyMuPDF.

The package has two functions:

- `detect_charts(image)` finds the charts on a page image and returns their
  bounding boxes. It runs on CPU with ONNX Runtime and a small bundled
  detector.
- `chart_to_table(image)` reads the data table behind one cropped chart image.
  It runs a vision-language chart model on a CUDA GPU or an Apple GPU.

Neither function needs PyMuPDF. Both take a `PIL.Image.Image`, a file path or
a `numpy.ndarray`, so the images can come from PyMuPDF or from anywhere else.

## Install

Chart detection only:

```
pip install pymupdf-chart
```

Chart detection and chart-to-table extraction:

```
pip install "pymupdf-chart[table]"
```

`chart_to_table` needs a GPU. On Linux and Windows that is a CUDA build of
PyTorch. If pip installs a CPU-only PyTorch on your system, install a CUDA
build first, following the instructions on pytorch.org, and then install
`pymupdf-chart[table]`. On a Mac with Apple Silicon the standard PyTorch
build is enough.

The package needs Python 3.11 or later. The `python3` that comes with macOS
can be older, so check `python3 --version` and create the environment with a
newer interpreter if needed, for example `python3.12 -m venv venv`.

## Examples

### Detect charts on a page image

```python
from pymupdf_chart import detect_charts

for region in detect_charts("page.png"):
    print(region.bbox, region.score)
```

`region.bbox` is `(x0, y0, x1, y1)` in pixels of the image you passed, with
the origin at the top left. Regions are sorted by score, highest first. The
optional `threshold` argument (default 0.5) sets the minimum score.

### Extract the table from a chart image

```python
from pymupdf_chart import chart_to_table

table = chart_to_table("chart.png")
print(table.rows)           # (("Category", "Revenue"), ("Q1", "12"), ...)
print(table.to_markdown())  # | Category | Revenue |\n| --- | --- |\n...
print(table.raw)            # the model's decoded output
```

`table.rows` holds the cells as strings, header row first. It is empty when the
model did not answer with a table, and `to_markdown()` then returns `""`.
Without a `device` argument a CUDA GPU is used when there is one, otherwise
the Apple GPU. Pass `device="cuda:1"` to use another CUDA GPU.

### From a PDF page

PyMuPDF is used here only to render images. The page is rendered once with
its long side at 1024 px for detection, and each chart is rendered again at a
higher resolution for the chart model.

```python
import pymupdf
from PIL import Image
from pymupdf_chart import chart_to_table, detect_charts


def to_image(pixmap):
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


doc = pymupdf.open("report.pdf")
page = doc[0]  # this example assumes page.rotation == 0

# 1. Render the page with its long side at 1024 px and detect charts.
scale = 1024 / max(page.rect.width, page.rect.height)
page_image = to_image(page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False))

for region in detect_charts(page_image):
    # 2. Convert the pixel box to page points.
    x0, y0, x1, y1 = (value / scale for value in region.bbox)
    clip = (pymupdf.Rect(x0, y0, x1, y1) + (-2, -2, 2, 2)) & page.rect  # 2 pt margin

    # 3. Render the chart again at 2x (144 dpi) and read its table.
    chart_image = to_image(page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False))
    table = chart_to_table(chart_image)
    print(table.to_markdown())
```

## Model download

The chart model used by `chart_to_table` is about 1.85 GB. It is not part of
the package. On the first call it is downloaded from the Hugging Face
repository `artifex-software/pymupdf-chart-to-table` into the Hugging Face
cache, and later calls use the cached copy. The repository revision is pinned
in the package, and every model file is checked against a pinned SHA-256
digest once per process before the model is loaded. `detect_charts` never
downloads anything.

Nothing is downloaded when a call cannot succeed: the image, the optional
dependencies and the GPU are checked first.

The usual Hugging Face settings apply. For example, with `HF_HUB_OFFLINE=1`
only the cache is used.

To use a local folder instead of the cache, pass `model_dir=` or set the
environment variable `PYMUPDF_CHART_MODEL_DIR`. The argument takes precedence
over the variable. A local folder that is missing or incomplete is an error;
there is no fallback to downloading. To fill such a folder:

```
hf download artifex-software/pymupdf-chart-to-table --revision 5c5f87460f3758e8d4852895b52f601571f50f24 --local-dir ./pymupdf-chart-model
```

## Input notes

- `detect_charts` expects an upright page image. A rotated page should be
  rendered upright, and the boxes refer to the upright image.
- The detector was trained on pages rendered with the long side at 1024 px.
  Render pages at that size when you can. Images of other sizes are resampled
  to a long side of 1024 px before detection, which gives results close to,
  but not always the same as, a page rendered at 1024 px directly.
- For `chart_to_table`, crop each chart from a rendering at 2x (144 dpi) or
  more. Cropping from the 1024 px detection image gives the model a smaller
  image and measurably worse tables.

## Limitations

- Extracted values can be wrong. Check them before relying on them.
- Values that are not printed as labels in the chart are estimates read from
  the drawing.
- A figure with several panels may be detected as one chart, or missed.
- `chart_to_table` can return a table for an image that is not a chart.
- Boxes come from the image alone. They are not snapped to the text, vector
  graphics or images of the page, so axis labels or legends near the edge can
  be cut off. The 2 pt margin in the example above helps with that.
- Output can differ slightly between PyTorch and Transformers versions, and
  between CUDA and Apple GPUs.

## Requirements

- Python 3.11 or later.
- `detect_charts`: NumPy, ONNX Runtime and Pillow, installed with the package.
- `chart_to_table`: the `table` extra and either an NVIDIA GPU with CUDA and
  about 2 GB of free GPU memory, or a Mac with Apple Silicon. CPU is not
  supported.
- Tested on Linux x86-64 with Python 3.12, PyTorch 2.12 and 2.15 with CUDA,
  and Transformers 5.13 and 5.23, and on Windows 11 with Python 3.13,
  PyTorch 2.15 with CUDA and Transformers 5.23. Also run on a Mac with Apple
  Silicon with PyTorch 2.15 and Transformers 5.24.

## Licensing

pymupdf-chart is maintained by [Artifex Software, Inc.](https://artifex.com)

- **Open source** — [GNU AGPL v3](https://www.gnu.org/licenses/agpl-3.0.html); see `COPYING`. Free for open-source projects.
- **Commercial** — separate commercial licences available from [Artifex](https://artifex.com/licensing) for proprietary applications.

The bundled chart detector (`pymupdf_chart/resources/chart_finder.onnx`) is
covered by the same license as the code. It is based on PP-YOLOE+ from
PaddleDetection (Copyright (c) PaddlePaddle Authors, Apache License 2.0) and
was trained for chart detection. A copy of the Apache License 2.0 is in
`pymupdf_chart/resources/LICENSE-APACHE-2.0.txt`.

The chart model weights downloaded from Hugging Face are licensed under the
Apache License 2.0. The chart model is fine-tuned from PaddleOCR-VL.
