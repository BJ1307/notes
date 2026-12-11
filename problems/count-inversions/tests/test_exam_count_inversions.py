import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_count_inversions", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import inversions as I  # noqa: E402


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    cases = [[], [1], [2, 1], [1, 1, 1], [2, 4, 1, 3, 5], list(range(50, 0, -1))] + [list(rng.integers(0, 20, n)) for n in (5, 30, 200)]
    for a in cases:
        a = [int(v) for v in a]
        want = I.count_inversions_brute(a)
        assert exam.count_inversions(a) == want
        out = subprocess.run([str(exe)], input=" ".join(map(str, a)), capture_output=True, text=True, check=True).stdout
        assert int(out) == want
