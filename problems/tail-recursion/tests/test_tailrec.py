import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import tailrec as T  # noqa: E402


def test_all_versions_agree():
    for n in (0, 1, 2, 10, 500):
        want = n * (n + 1) // 2
        assert T.sum_plain(n) == T.sum_tail(n) == T.sum_loop(n) == T.trampoline(T.sum_tramp, n) == want
    assert T.fact_tail(10) == 3628800 and T.gcd(84, 36) == 12


def test_python_has_no_tco_but_trampoline_is_flat():
    assert T.depth_reached("tail", 300) == T.depth_reached("plain", 300) == 301
    assert T.depth_reached("tramp", 300) == T.depth_reached("tramp", 10) <= 4
    assert T.max_depth_ok(T.sum_tail, 1000) < 1000
    assert T.trampoline(T.sum_tramp, 200_000) == 200_000 * 200_001 // 2
    assert T.bisect_max(lambda n: n <= 37, 0, 1000) == 37


def test_cpp_o2_turns_tail_call_into_loop(tmp_path):
    src = HERE.parent / "code" / "tailrec.cpp"
    o0, o2 = tmp_path / "o0", tmp_path / "o2"
    subprocess.run(["g++", "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(o0)], check=True)
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(o2)], check=True)
    n = 20_000_000
    run = lambda exe, w: subprocess.run([str(exe), w, str(n)], capture_output=True, text=True)
    assert run(o2, "tail").stdout.strip() == str(n * (n + 1) // 2)
    assert run(o0, "tail").returncode != 0          # 不优化：栈溢出
    assert run(o2, "raii").returncode != 0          # 有析构函数：不是尾调用，优化也救不了
    assert run(o0, "loop").stdout.strip() == str(n * (n + 1) // 2)


def test_fib_tail_is_linear():
    for n in range(0, 20):
        assert T.fib_naive(n) == T.fib_tail(n) == T.fib_loop(n)
    v1, c1 = T.count_calls(T.fib_naive, 20)
    v2, c2 = T.count_calls(T.fib_tail, 20)
    assert v1 == v2 == 6765 and c1 == 21891 and c2 == 21


def test_clang_musttail(tmp_path):
    import shutil
    import pytest
    if not shutil.which("clang++"):
        pytest.skip("没有 clang++")
    code = HERE.parent / "code"
    exe = tmp_path / "mt"
    subprocess.run(["clang++", "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", str(code / "musttail.cpp"), "-o", str(exe)], check=True)
    n = 50_000_000
    assert subprocess.run([str(exe), str(n)], capture_output=True, text=True).stdout.strip() == str(n * (n + 1) // 2)
    bad = subprocess.run(["clang++", "-std=c++17", "-O0", str(code / "musttail_bad.cpp"), "-o", str(tmp_path / "bad")], capture_output=True, text=True)
    assert bad.returncode != 0 and "non-trivial destructor" in bad.stderr
