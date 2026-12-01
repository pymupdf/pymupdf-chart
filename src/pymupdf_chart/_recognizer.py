"""
Chart-to-table recognition with a fine-tuned PaddleOCR-VL model.

The model is resolved from an explicit folder, the PYMUPDF_CHART_MODEL_DIR
environment variable, or a pinned Hugging Face snapshot that is downloaded on
first use.  Nothing is downloaded until the input, the optional dependencies
and the GPU have been checked.
"""

import hashlib
import os
import threading
from pathlib import Path

from . import _images
from ._postprocess import ChartTable, _table_from_raw

REPO_ID = "artifex-software/pymupdf-chart-to-table"
REVISION = "5c5f87460f3758e8d4852895b52f601571f50f24"
MODEL_FILES = {
    "chat_template.jinja": "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8",
    "config.json": "3fedb1a63516cfa82d92ecf8acfa444fee711d4c1520387ddaf5a93e08dfb900",
    "generation_config.json": "d011cece9c2618beb1942963f6552682e82e6a64904c574fb9ffd65373c82a7b",
    "model.safetensors": "0e32dec19e03eee6a06b0d1aec4f906b84dbd61b538b0f36abcbef6f8b64e954",
    "processor_config.json": "50df98cb3f05f928176dc732d490b5665c0d573690724005ab8ae1f47371809d",
    "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
    "tokenizer_config.json": "ffaf1d46e723aa1b26bd8d6c4606de25c5b3873e9c6c43332b737cf4df711338",
}
MODEL_DIR_ENV = "PYMUPDF_CHART_MODEL_DIR"
PROMPT = "Chart Recognition:"
MAX_NEW_TOKENS = 2048
CUDA_DTYPE = "bfloat16"
MPS_DTYPE = "float32"   # not yet confirmed on Apple hardware

_load_lock = threading.Lock()
_generate_lock = threading.Lock()
_verified = set()       # resolved model folders whose files passed the SHA-256 check
_loaded = {}            # (resolved folder, device) -> (model, processor)


def chart_to_table(image, *, device=None, model_dir=None) -> ChartTable:
    """
    Recognize the table behind one chart image.

    Parameters
    ----------
    image     : a single chart, cropped.  PIL.Image.Image, str or os.PathLike
                path, or numpy.ndarray of dtype uint8 with shape (H, W, 3) (RGB)
                or (H, W) (gray).  Transparency is composited on white.
    device    : a CUDA device name such as "cuda" or "cuda:1".  None means
                "cuda".  CPU is not supported.
    model_dir : a local folder holding the model files.  When None, the
                PYMUPDF_CHART_MODEL_DIR environment variable is used, and when
                that is unset the pinned model is taken from the Hugging Face
                cache, downloading it on first use.

    Returns
    -------
    ChartTable
    """
    picture = _images.to_rgb(image)
    _images.check_aspect_ratio(picture)
    torch, transformers, hub = _import_dependencies()
    name = _resolve_device(torch, device)
    folder = _resolve_model_dir(model_dir, hub)
    model, processor = _load(folder, name, torch, transformers)
    with _generate_lock:
        raw = _generate(model, processor, picture, torch)
    return _table_from_raw(raw)


def _import_dependencies():
    try:
        import torch
        import transformers
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "chart_to_table needs PyTorch, Transformers and huggingface_hub;"
            ' install them with: pip install "pymupdf-chart[table]"') from exc
    _check_torchvision()
    return torch, transformers, huggingface_hub


def _check_torchvision():
    """
    Raise a readable error when the installed torchvision cannot be imported.

    Transformers imports torchvision when it is installed.  A torchvision whose
    compiled extension did not load fails there, after the model has been
    downloaded, with an error that does not name the cause.
    """
    try:
        import torchvision  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == "torchvision":
            return      # not installed: nothing to check
        cause = exc
    except Exception as exc:
        cause = exc
    else:
        return
    raise ImportError(
        "chart_to_table could not import the installed torchvision"
        f" ({type(cause).__name__}: {cause}). To see why, set the environment"
        " variable TORCHVISION_WARN_WHEN_EXTENSION_LOADING_FAILS=1 and run"
        ' python -c "import torchvision". Common causes are a torchvision'
        " build that does not match the installed torch, and a system policy"
        " that blocks its libraries.") from cause


def _mps_available(torch):
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def _resolve_device(torch, device):
    if device is None:
        if torch.cuda.is_available():
            return "cuda"
        if _mps_available(torch):
            return "mps"
        raise RuntimeError("chart_to_table needs a CUDA GPU or an Apple GPU"
                           " (MPS); CPU is not supported")
    name = str(device)
    if name == "mps":
        if not _mps_available(torch):
            raise RuntimeError("device 'mps' was requested, but this PyTorch"
                               " has no usable Apple GPU (MPS)")
        return name
    if not name.startswith("cuda"):
        raise ValueError(f"device must be 'mps' or a CUDA device such as 'cuda'"
                         f" or 'cuda:1', not {name!r}")
    try:
        parsed = torch.device(name)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid CUDA device name {name!r}") from exc
    if parsed.type != "cuda":
        raise ValueError(f"device must be a CUDA device, not {name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("chart_to_table needs a CUDA GPU; CPU is not supported")
    return name


def _resolve_model_dir(model_dir, hub):
    """Return the model folder: argument, environment variable, or HF snapshot."""
    if model_dir is None:
        model_dir = os.environ.get(MODEL_DIR_ENV) or None
    if model_dir is not None:
        folder = Path(model_dir).expanduser()
        if not folder.is_dir():
            raise RuntimeError(f"chart model folder not found: {folder}")
        source = "chart model folder"
    else:
        try:
            folder = Path(hub.snapshot_download(
                repo_id=REPO_ID, revision=REVISION, allow_patterns=list(MODEL_FILES)))
        except Exception as exc:
            raise RuntimeError(
                f"could not get the chart model {REPO_ID} at revision {REVISION}"
                f" from the Hugging Face cache or by download ({type(exc).__name__});"
                f" check network access, or pass model_dir= or set {MODEL_DIR_ENV}"
                " to a local copy of the model") from exc
        source = "chart model snapshot"
    missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"incomplete {source} {folder}: missing "
                           + ", ".join(missing))
    return folder.resolve()


def _verify(folder):
    """Check every model file against its pinned SHA-256, once per folder."""
    key = str(folder)
    if key in _verified:
        return
    for name, expected in MODEL_FILES.items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"SHA-256 mismatch for {name} in {folder}")
    _verified.add(key)


def _load(folder, device, torch, transformers):
    """Return the cached (model, processor) for this folder and device."""
    key = (str(folder), device)
    with _load_lock:
        entry = _loaded.get(key)
        if entry is None:
            _verify(folder)
            processor = transformers.AutoProcessor.from_pretrained(
                str(folder), trust_remote_code=False)
            dtype = getattr(torch, MPS_DTYPE if device == "mps" else CUDA_DTYPE)
            model = (
                transformers.AutoModelForImageTextToText.from_pretrained(
                    str(folder), dtype=dtype, trust_remote_code=False)
                .to(device)
                .eval()
            )
            entry = (model, processor)
            _loaded[key] = entry
    return entry


def _generate(model, processor, picture, torch):
    """Return the model's decoded output for one RGB image, stripped."""
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": picture},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    n_in = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )
    return processor.decode(out[0][n_in:], skip_special_tokens=True).strip()
