import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import defaults_demo as D  # noqa: E402
import find_mutable_defaults as M  # noqa: E402


def test_checker_finds_mutable_defaults():
    assert M.mutable_defaults(D) == [("append_bad", "lst", "list"), ("fib", "_cache", "dict")]
