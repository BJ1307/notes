import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import refcount as RC  # noqa: E402


def test_python_analogy():
    out = RC.ownership()
    assert "b = a 之后：3" in out[2] and out[-1] == "  - Order 1 析构"
    out = RC.cycle()
    i_del = [k for k, s in enumerate(out) if s.startswith("  - Order")]
    i_msg = [k for k, s in enumerate(out) if "del a, b 之后" in s][0]
    assert len(i_del) == 2 and min(i_del) > i_msg          # 只有 collect 之后才析构
    out = RC.weak()
    assert out[-1].endswith("None")


def test_cpp_demos():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "smartptr.cpp"))
    u = cpprun.run(exe, "unique\n")
    assert "sizeof(unique_ptr<Order>) = 8" in u and "移动后 b 是空的" in u and "函数指针删除器：sizeof = 16" in u
    assert u.count("  + Order") == u.count("  - Order") == 6   # 每个对象都被释放了
    s = cpprun.run(exe, "shared\n")
    for line in ("make_shared 之后：use_count = 1", "再放进 3 个位置：use_count = 5", "按值传进函数（多了一份）：use_count = 2",
                 "2 次分配；make_shared：1 次分配"):
        assert line in s
    c = cpprun.run(exe, "cycle\n")
    assert "还活着 2 个对象" in c and "还活着 0 个对象" in c and "expired() = true" in c
    sn = cpprun.run(exe, "snapshot\n")
    assert "对不上的次数：0" in sn and sn.index("- Config v1 析构") > sn.index("交易线程手里的仍是 version 1")
    assert "bad_weak_ptr" in cpprun.run(exe, "self\n")


def test_my_unique():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "my_unique.cpp"))
    out = cpprun.run(exe, "")
    assert "b 是空的，c 指向 Order 2" in out and "sizeof(MyUnique<Order>) = 8" in out
    assert out.index("- Order 3 析构") < out.index("d 指向 Order 2")      # 移动赋值先释放原来的对象
    assert out.count("构造") == out.count("析构") == 3
