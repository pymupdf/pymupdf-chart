"""Input conversion and validation shared by both public functions.

Pillow is imported inside the functions so that importing the package stays
cheap.
"""

import os

# The chart model's image processor refuses images whose sides differ by more
# than this factor.
MAX_ASPECT_RATIO = 200


def to_rgb(image):
    """
    Return a new RGB ``PIL.Image.Image`` built from ``image``.

    Accepts a ``PIL.Image.Image``, a ``str`` or ``os.PathLike`` path, or a
    ``numpy.ndarray`` of dtype uint8 with shape (H, W, 3) (RGB) or (H, W)
    (gray).  Transparency is composited on white.  The caller's object is not
    modified.  Raises ``TypeError`` for any other input and ``ValueError`` for
    an image with a side of length 0.
    """
    from PIL import Image

    if isinstance(image, Image.Image):
        picture = _flatten(image)
    elif isinstance(image, (str, os.PathLike)):
        with Image.open(os.fspath(image)) as opened:
            opened.load()
            picture = _flatten(opened)
    elif _is_ndarray(image):
        picture = _from_array(image)
    else:
        raise TypeError('image must be a PIL.Image.Image, a str or os.PathLike'
                        ' path, or a numpy.ndarray; got'
                        f' {type(image).__name__}')
    if picture.width == 0 or picture.height == 0:
        raise ValueError(f'image has a side of length 0: {picture.size}')
    return picture


def check_aspect_ratio(picture):
    """Raise ``ValueError`` if the long side exceeds MAX_ASPECT_RATIO x the short side."""
    width, height = picture.size
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        raise ValueError(f'image aspect ratio {width}x{height} exceeds'
                         f' {MAX_ASPECT_RATIO}:1')


def _flatten(picture):
    """Convert to RGB, compositing any transparency on white."""
    from PIL import Image

    if picture.mode in ('RGBA', 'RGBa', 'LA', 'La', 'PA') or 'transparency' in picture.info:
        rgba = picture.convert('RGBA')
        background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert('RGB')
    return picture.convert('RGB')


def _is_ndarray(value):
    import numpy as np

    return isinstance(value, np.ndarray)


def _from_array(array):
    import numpy as np
    from PIL import Image

    if array.dtype != np.uint8:
        raise TypeError(f'numpy image must have dtype uint8, not {array.dtype}')
    if not (array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 3)):
        raise TypeError('numpy image must have shape (H, W, 3) or (H, W),'
                        f' not {array.shape}')
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f'image has a side of length 0: {array.shape}')
    # A contiguous private copy: Pillow reads (H, W) uint8 as mode "L" and
    # (H, W, 3) uint8 as mode "RGB".
    picture = Image.fromarray(np.array(array, dtype=np.uint8, order='C', copy=True))
    return picture.convert('RGB')
