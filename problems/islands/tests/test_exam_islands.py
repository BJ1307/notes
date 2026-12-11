import copy
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_islands", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import islands as I  # noqa: E402


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    grids = [[[0]], [[1]], [[1, 1, 1], [1, 0, 1], [1, 1, 1]]]
    grids += [rng.choice([0, 1], (r, c), p=[p, 1 - p]).tolist() for r, c, p in ((5, 5, 0.5), (8, 12, 0.6), (20, 20, 0.45), (30, 7, 0.7)) for _ in range(5)]
    for g in grids:
        want = (I.largest_island(copy.deepcopy(g)), I.has_enclave(copy.deepcopy(g)))
        assert (exam.largest_island(g), exam.has_enclave(g)) == want
        inp = f"{len(g)} {len(g[0])}\n" + "\n".join(" ".join(map(str, r)) for r in g)
        out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split()
        assert (int(out[0]), bool(int(out[1]))) == want
    big = [[0] * 300 for _ in range(300)]                 # 全是陆地：递归版会很深，栈版没问题
    assert exam.largest_island(big) == 90000
