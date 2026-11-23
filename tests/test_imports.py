import sys
import textwrap
import types

import pytest

HEAVY = ("pymupdf", "fitz", "torch", "transformers", "huggingface_hub",
         "onnxruntime", "PIL")


def _fake_torchvision(folder, body):
    """Create an importable `torchvision` package whose __init__ is `body`."""
    package = folder / "torchvision"
    package.mkdir()
    (package / "__init__.py").write_text(body, encoding="utf-8")
    return str(folder)


def test_import_is_light_and_surface_is_small(python_subprocess):
    code = textwrap.dedent(f"""
        import sys
        import pymupdf_chart

        loaded = [name for name in {HEAVY!r} if name in sys.modules]
        assert not loaded, loaded
        public = sorted(name for name in vars(pymupdf_chart) if not name.startswith("_"))
        assert public == ["ChartRegion", "ChartTable", "chart_to_table", "detect_charts"], public
        assert sorted(pymupdf_chart.__all__) == public
        assert pymupdf_chart.__version__ == "0.1.0"
        print("ok")
    """)
    result = python_subprocess(code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ok"


def test_chart_to_table_rejects_bad_input_before_heavy_imports(python_subprocess):
    code = textwrap.dedent("""
        import sys
        from PIL import Image
        import pymupdf_chart

        try:
            pymupdf_chart.chart_to_table(Image.new("RGB", (2400, 10), "white"))
        except ValueError:
            pass
        else:
            raise AssertionError("2400x10 image was accepted")

        try:
            pymupdf_chart.chart_to_table(b"not an image")
        except TypeError:
            pass
        else:
            raise AssertionError("bytes were accepted")

        loaded = [name for name in ("torch", "transformers", "huggingface_hub")
                  if name in sys.modules]
        assert not loaded, loaded
        print("ok")
    """)
    result = python_subprocess(code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ok"


def test_torchvision_that_fails_to_import_is_reported(python_subprocess, tmp_path):
    root = _fake_torchvision(
        tmp_path, 'raise RuntimeError("operator torchvision::nms does not exist")\n')
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {root!r})
        from pymupdf_chart import _recognizer

        try:
            _recognizer._check_torchvision()
        except ImportError as exc:
            text = str(exc)
            assert "could not import the installed torchvision" in text, text
            assert "RuntimeError: operator torchvision::nms does not exist" in text, text
            assert "TORCHVISION_WARN_WHEN_EXTENSION_LOADING_FAILS=1" in text, text
            assert isinstance(exc.__cause__, RuntimeError), repr(exc.__cause__)
        else:
            raise AssertionError("a torchvision that fails to import was accepted")
        print("ok")
    """)
    result = python_subprocess(code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ok"


def test_torchvision_that_imports_or_is_absent_passes(python_subprocess, tmp_path):
    root = _fake_torchvision(tmp_path, "")
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {root!r})
        from pymupdf_chart import _recognizer

        assert _recognizer._check_torchvision() is None
        sys.modules["torchvision"] = None      # import now fails as "not installed"
        assert _recognizer._check_torchvision() is None
        print("ok")
    """)
    result = python_subprocess(code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ok"


def test_dependency_check_includes_torchvision(monkeypatch):
    from pymupdf_chart import _recognizer

    for name in ("torch", "transformers", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    def broken():
        raise ImportError("torchvision is broken")

    monkeypatch.setattr(_recognizer, "_check_torchvision", broken)
    with pytest.raises(ImportError, match="torchvision is broken"):
        _recognizer._import_dependencies()
