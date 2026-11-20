import textwrap

HEAVY = ("pymupdf", "fitz", "torch", "transformers", "huggingface_hub",
         "onnxruntime", "PIL")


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
