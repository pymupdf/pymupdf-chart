import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def data_dir():
    return DATA


@pytest.fixture(scope="session")
def expected():
    with open(DATA / "expected.json", encoding="utf-8") as stream:
        return json.load(stream)


def run_python(code):
    """Run `code` in a fresh interpreter and return the completed process."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=dict(os.environ), timeout=300)


@pytest.fixture(scope="session")
def python_subprocess():
    return run_python
