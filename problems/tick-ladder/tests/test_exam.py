import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import tick_ladder_exam as exam  # noqa: E402
import ladder as L  # noqa: E402


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "tick_ladder_exam.cpp"), "-o", str(exe)], check=True)
    ref = L.Ladder(L.HKEX_TABLE, L.HKEX_MAX)
    E = exam.Ladder(ref.lo, ref.tick, ref.max)
    prices = ref.all_prices()
    rng = random.Random(0)
    lines, want = [], []
    for _ in range(400):
        p = rng.choice(prices) if rng.random() < 0.9 else rng.randint(0, ref.max + 50)
        n = rng.randint(-3000, 3000)
        try:
            w = ref.to_units(ref.move(p, n))
        except L.LadderError:
            w = "ERR"
        try:
            g = E.move(p, n)
        except ValueError:
            g = "ERR"
        assert g == w
        lines.append(f"M {p} {n}"); want.append(str(w))
        q = rng.choice(prices)
        try:
            w2 = ref.count(p, q)
        except L.LadderError:
            w2 = "ERR"
        try:
            g2 = E.count(p, q)
        except ValueError:
            g2 = "ERR"
        assert g2 == w2
        lines.append(f"C {p} {q}"); want.append(str(w2))
    inp = f"{len(ref.lo)} {ref.max}\n" + "\n".join(f"{a} {b}" for a, b in zip(ref.lo, ref.tick)) + "\n" + "\n".join(lines)
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
    assert [line.split()[0] for line in out] == want


def test_exam_rejects_bad_config():
    import pytest
    with pytest.raises(ValueError):
        exam.Ladder([25, 100], [4, 10], 200)       # 0.25 到 1.00 用价位 0.004：75 不是 4 的倍数
    L = exam.Ladder([995, 1000], [1, 2], 1006)
    assert (L.move(998, 3), L.count(998, 1004), L.move(1004, -4), L.count(995, 1006)) == (1002, 5, 998, 9)
