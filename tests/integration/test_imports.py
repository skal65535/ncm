import subprocess
import sys


def test_demo_import_independent_of_training():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import demo.app
assert not any(name.startswith(('scripts.train_', 'train_')) for name in sys.modules)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_optional_import_diagnostic():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["rouge_score"] = None
from demo.runtimes import XSumRuntime
from pathlib import Path
assert not XSumRuntime(Path("missing")).metadata()["available"]
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "rouge_score" in result.stderr
