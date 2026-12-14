import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import bench as B  # noqa: E402
import cpprun  # noqa: E402


def test_same_results_everywhere():
    x = B.prices(200_000, 7)
    ref = B.path_pnl(x.tolist())
    assert B.path_pnl(x) == ref
    f = B.load_fastpath(HERE.parent / "code" / "fastpath.cpp", tempfile.mkdtemp())
    pnl, trades = f(x)
    assert trades == ref[1] and abs(pnl - ref[0]) < 1e-6
    assert B.sum_loop(100_000) == B.sum_numpy(100_000) == 100_000 * 99_999 // 2


def test_memory_and_gil():
    lst, arr, ideal = B.memory_sizes(200_000)
    assert lst > 3.5 * arr and arr < 1.01 * ideal + 1000
    t1, t2 = B.gil_threads(1, 600_000), B.gil_threads(2, 600_000)
    assert t2 > 0.6 * t1                              # 有 GIL：两个线程不会快一倍


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "bench.cpp"))
    out = cpprun.run(exe, "path 200000 7\n").split()
    pnl, trades = B.path_pnl(B.prices(200_000, 7).tolist())
    assert abs(float(out[2]) - pnl) < 1e-5 and int(out[4]) == trades
    out = cpprun.run(exe, "sum 1000000\n").split()
    assert int(out[1]) == B.sum_loop(1_000_000)


def test_cache_demo_sums_agree():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cache_demo.cpp"))
    out = cpprun.run(exe, "").split()
    sums = [out[i + 4] for i in range(0, len(out), 5)]
    times = [float(out[i + 1]) for i in range(0, len(out), 5)]
    assert sums == ["7999998000000"] * 3
    assert times[1] > 2 * times[0]                       # 打乱的指针明显慢于连续数组
