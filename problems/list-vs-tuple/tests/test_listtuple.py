"""第 52 题：扩容公式、+= 语义、t[1] += [3] 的坑、不可哈希、拷贝；C++ 版本的输出。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import listtuple as L  # noqa: E402


def test_growth_matches_formula():
    assert L.growth(500) == L.predicted_growth(500)
    assert 7 < L.copies_per_append(100_000) < 10          # 约 1/(1.125−1) = 8


def test_semantics():
    (k1, b1, a1, same1, alias1), (k2, b2, a2, same2, alias2) = L.iadd_demo()
    assert same1 and alias1 == [1, 2, 3]
    assert not same2 and alias2 == (1, 2)
    msg, t = L.gotcha()
    assert "does not support item assignment" in msg and t == (1, [2, 3])
    ops = [op for op, _ in L.bytecode("t[1] += [3]")]
    assert ops.index("BINARY_OP") < ops.index("STORE_SUBSCR")   # 先原地 +=，再写回 tuple（这一步才报错）
    ops = L.bytecode("x = (1, 2, 3)")
    assert ops[0] == ("LOAD_CONST", "(1, 2, 3)")                  # 常量折叠


def test_hash_and_copy():
    h = {name: ok for name, ok, _ in L.hashability()}
    assert h["(1, 2)"] and not h["(1, [2])"] and not h["[1, 2]"]
    steps = dict((a, b) for a, b in L.broken_dict()[:4])
    assert list(steps.values()) == [True, False, False, False]
    rows = L.copies()
    assert all(r[1] for r in rows[:4]) and not rows[4][1]
    assert all(r[2] is False for r in rows[:4])


def test_ctypes_hack_and_sizes():
    before, after = L.ctypes_hack()
    assert before.split()[-1] == after.split()[-1] and "999" in after
    for n, st, sl, sa in L.sizes([0, 5, 50]):
        assert st < sl <= sa


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "listtuple.cpp")
    caps = [int(ln.split()[3]) for ln in cpprun.run(exe, "growth 100\n").splitlines()]
    assert caps == [0, 1, 2, 4, 8, 16, 32, 64, 128]
    out = cpprun.run(exe, "shallow\n")
    assert "[2, 3, 4]" in out
    out = cpprun.run(exe, "map\n")
    assert "= 0" in out and "= 1" in out
