"""考场版：C++ 的 Pool 和 Python 的下标版内存池行为一致（后进先出复用、满了扩容），并和 pool.py 的随机测试对拍。"""
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import pool_exam as E  # noqa: E402


def test_cpp_exam():
    out = cpprun.run(cpprun.compile_cpp(str(HERE.parent / "code" / "pool_exam.cpp")), "")
    assert "d 用的正是 b 的格子：是" in out and "e 是第一块的最后一个格子：是" in out and "f 来自新的一块（不在第一块的范围里）：是" in out
    assert "a 1 100.50 10，c 3，d 4，e 5，f 6" in out


def test_python_exam_lifo_and_growth():
    out = subprocess.run([sys.executable, str(HERE.parent / "code" / "pool_exam.py")], capture_output=True, text=True, check=True).stdout
    assert "True" in out and "False" not in out
    rng = random.Random(67)
    p, live = E.Pool(2), {}
    for k in range(5000):
        if live and rng.random() < 0.45:
            i = rng.choice(list(live))
            p.free(i)
            del live[i]
            assert p.alloc(("again", k)) == i              # 后进先出：刚还的格子马上被复用
            live[i] = ("again", k)
        else:
            i = p.alloc(k)
            assert i not in live
            live[i] = k
        for j, obj in live.items():
            assert p.slots[j] == obj
