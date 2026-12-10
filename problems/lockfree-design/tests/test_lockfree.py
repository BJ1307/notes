import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import aba  # noqa: E402
import cpprun  # noqa: E402


def test_aba_simulation():
    log, bad = aba.aba_scenario(tagged=False)
    assert bad and "成功" in log[4]
    log, bad = aba.aba_scenario(tagged=True)
    assert not bad and "失败" in log[4]


def test_cpp_structures():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "lockfree.cpp"))
    out = cpprun.run(exe, "spsc 2000000\n")
    assert out.count("order_ok yes") == 2
    out = cpprun.run(exe, "stack 300000 2\n")
    assert "nodes_back 64 of 64 distinct yes conflicts 0" in out
