import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import defaults as D  # noqa: E402


def test_bad_accumulates_good_does_not():
    import importlib
    importlib.reload(D)                                     # 重新执行 def，拿到一个新的默认列表
    bad = D.trace_calls(D.add_order_bad, 3)
    assert [r[1] for r in bad] == [["o1"], ["o1", "o2"], ["o1", "o2", "o3"]]
    assert len({r[2] for r in bad}) == 1                    # 一直是同一个对象
    assert D.add_order_bad.__defaults__[0] is D.add_order_bad("x")
    good = D.trace_calls(D.add_order_good, 3)
    assert [r[1] for r in good] == [["o1"], ["o2"], ["o3"]] and D.add_order_good.__defaults__ == (None,)
    assert D.add_order_good("a", ["z"]) == ["z", "a"]


def test_timestamp_and_class_attribute():
    a = D.log_bad("A")
    time.sleep(0.002)
    assert D.log_bad("B")[0] == a[0]
    g1 = D.log_good("A")
    time.sleep(0.002)
    assert D.log_good("B")[0] > g1[0]
    D.Strategy.orders.clear()
    s1, s2 = D.Strategy("mm"), D.Strategy("arb")
    s1.send("buy")
    assert s2.orders == [("mm", "buy")]
    f1, f2 = D.StrategyFixed("mm"), D.StrategyFixed("arb")
    f1.send("buy")
    assert f2.orders == []
    assert D.memo_fib(30) == 832040


def test_cpp_default_args_reevaluated():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "defaults.cpp"))
    out = cpprun.run(exe, "").strip().split("\n")
    assert out[0].endswith("size 1: o1") and out[2].endswith("size 1: o3")      # 每次都是新的空列表
    assert out[3] == "make_book called 3 times"
    assert out[6].endswith("size 3: o1 o2 o3")                                   # static 局部变量会累积
    assert out[7] == "1001 A" and out[8] == "1002 B"                              # 默认实参每次重新求值


def test_iadd_and_late_binding():
    import importlib
    importlib.reload(D)
    assert D.add_iadd("a") == ["a"] and D.add_iadd("b") == ["a", "b"]          # += 原地改了默认值
    assert D.add_concat("a") == ["a"] and D.add_concat("b") == ["b"]          # 新列表，默认值不变
    assert D.add_concat.__defaults__ == ([],)
    assert D.late_binding() == ([2, 2, 2], [0, 1, 2])
