"""第 17 题的演示代码：Python 和 C++ 的输出就是讲义里说的那样。"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import defaults_demo as dd  # noqa: E402


def test_mutable_default_is_shared():
    first = dd.append_bad(1)
    second = dd.append_bad(2)
    assert first is second and second[-2:] == [1, 2]
    assert dd.append_bad.__defaults__[0] is second
    assert dd.append_good(1) == [1] and dd.append_good(2) == [2]


def test_default_evaluated_once():
    assert dd.stamp() == dd.stamp() == dd.stamp.__defaults__[0]


def test_cache_and_closures():
    assert dd.fib(80) == 23416728348467685
    assert [f() for f in dd.closures_late()] == [2, 2, 2]
    assert [f() for f in dd.closures_fixed()] == [0, 1, 2]


def test_dataclass():
    p, q = dd.Portfolio(), dd.Portfolio()
    p.positions.append("ES")
    assert q.positions == []
    assert "default_factory" in dd.dataclass_rejects_mutable_default()


def test_python_demo_runs():
    out = subprocess.run([sys.executable, str(CODE / "defaults_demo.py")], capture_output=True, text=True, check=True).stdout
    assert "append_bad: [1, 2] [1, 2]" in out and "[2, 2, 2]" in out


def test_cpp_demo():
    exe = cpprun.compile_cpp(CODE / "defaults_demo.cpp")
    out = cpprun.run(exe)
    assert "append_to: [1] [2]  (size 1, 1)" in out
    assert "tag(): 1 2 3" in out and "static list size: 2" in out
    assert "through Derived&: Derived(derived default)" in out
    assert "through Base&:    Derived(base default)" in out
    assert "double -> Meters implicitly? 1   double -> SafeMeters implicitly? 0" in out
    assert "classify(0)=11 classify(1)=10 classify(7)=-1" in out
