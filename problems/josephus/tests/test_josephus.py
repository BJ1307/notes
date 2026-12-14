import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import josephus as J  # noqa: E402


def test_all_methods_agree_with_simulation():
    for N in range(1, 60):
        for k in range(1, 12):
            s = J.simulate(N, k)[0]
            assert J.f_rec(N, k) == s
            assert J.f_batch(N, k)[0] == s
            assert J.f_dseq(N, k) == s
    assert J.simulate(10, 1)[1] == [1, 3, 5, 7, 9, 2, 6, 0, 8]


def test_k1_closed_form_and_interpretation():
    for N in range(1, 3000):
        assert J.f_k1(N) == J.f_rec(N, 1)
    assert J.f_rec(1000, 1) == 976 and J.simulate_rounds(1000) == 0
    rows, s = J.laps(1000, 1)
    assert s == 976 and rows[0][2][-1] == 999 and rows[1][2][0] == 2 and rows[4][2][0] == 0
    assert J.f_rec(1000, 10) == 521 == J.simulate(1000, 10)[0]


def test_cpp_matches(tmp_path):
    exe = tmp_path / "jos"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "josephus.cpp"), "-o", str(exe)], check=True)
    cases = [(1000, 1), (1000, 10), (4567, 7), (123456, 3)]
    out = subprocess.run([str(exe)], input="".join(f"all {n} {k}\n" for n, k in cases),
                         capture_output=True, text=True, check=True).stdout.splitlines()
    for (n, k), line in zip(cases, out):
        p = line.split()
        want = J.f_rec(n, k)
        assert int(p[5]) == int(p[7]) == int(p[11]) == int(p[15]) == want


def test_order_fenwick():
    for n in range(1, 40):
        for k in range(0, 6):
            surv, order = J.simulate(n, k)
            assert J.order_fenwick(n, k) == order
