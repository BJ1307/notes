import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import pool as P  # noqa: E402


def test_python_pool():
    p = P.IndexPool(4)
    a, b, c = p.alloc(), p.alloc(), p.alloc()
    assert (a, b, c) == (0, 1, 2) and p.free_list() == [3]
    p.free(b)
    assert p.free_list() == [1, 3] and p.alloc() == 1
    with pytest.raises(RuntimeError):
        p.free(3)
    for seed in range(5):
        P.random_trace(2000, 4, seed)          # 会多次扩容


def test_cpp_pool():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "pool.cpp"))
    d = cpprun.run(exe, "demo\n")
    assert "格子 0、1、2" in d and "拿到格子 1" in d and "格子 2、0" in d
    s = cpprun.run(exe, "stress 300000 3\n")
    assert "corrupted 0 live_after 0" in s
    b = cpprun.run(exe, "bench 200000 1000\n")
    assert "bench pool" in b and "bench new_delete" in b
