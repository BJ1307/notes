import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_is_square", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import square_int as S  # noqa: E402


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    cases = [[(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (2, 0), (2, 1), (0, 1)], [(0, 0), (0, 0), (0, 0), (0, 0)],
             [(0, 0), (1, 1), (2, 0), (1, -1)], [(0, 0), (1, 0), (0, 1), (1, 2)], [(10**9, 10**9), (-10**9, 10**9), (-10**9, -10**9), (10**9, -10**9)]]
    for _ in range(300):                                  # 随机正方形打乱顺序，加上随机四边形
        x, y, a, b = map(int, rng.integers(-50, 50, 4))
        sq = [(x, y), (x + a, y + b), (x + a - b, y + b + a), (x - b, y + a)]
        cases.append(list(itertools.permutations(sq))[int(rng.integers(24))])
        cases.append([tuple(map(int, rng.integers(-3, 3, 2))) for _ in range(4)])
    lines = []
    for p in cases:
        want = S.is_square(p)
        assert exam.is_square(p) == want and exam.is_square_float([(float(u), float(v)) for u, v in p]) == want
        lines.append(" ".join(f"{u} {v}" for u, v in p))
    out = subprocess.run([str(exe)], input="\n".join(lines), capture_output=True, text=True, check=True).stdout.split()
    assert [bool(int(o)) for o in out] == [S.is_square(p) for p in cases]
