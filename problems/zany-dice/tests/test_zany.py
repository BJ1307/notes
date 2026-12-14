import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import zany as Z  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_zany_dice", str(HERE.parent / "code" / "zany_exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_prior_and_posterior():
    m, v = Z.posterior(np.array([3.0, 1000.0]), np.zeros(2), np.zeros(2))
    assert np.allclose(m, 5.5) and np.allclose(v, [8.25 / 3, 8.25 / 1000])
    m, v = Z.posterior(np.array([3.0]), np.array([6.0]), np.array([48.0]))
    assert abs(m[0] - (16.5 + 48) / 9) < 1e-12


def test_strategy_ranking():
    rng = np.random.default_rng(0)
    n, faces, mu = Z.draw_faces(rng, 400, "loguniform")
    res = {name: Z.play(s, n, faces, np.random.default_rng(1)).mean()
           for name, s in (("rr", Z.round_robin), ("greedy", Z.sample_mean_greedy), ("ucb", Z.make_ucb(0.8)))}
    oracle = (mu.max(1) * 1000).mean()
    assert res["rr"] < res["greedy"] < res["ucb"] < oracle and oracle - res["ucb"] < 200


def test_exam_code():
    assert exam.choose([500, 3, 40], [0, 0, 0], [0, 0, 0], 0) == 1          # 开局先试面数最少的
    rng = np.random.default_rng(3)
    tot, orc = [], []
    for _ in range(40):
        n = np.floor(3 * (1000 / 3) ** rng.random(20)).astype(int)
        faces = [rng.integers(1, 11, size=m) for m in n]
        tot.append(exam.play(n, lambda i: faces[i][rng.integers(len(faces[i]))]))
        orc.append(1000 * max(f.mean() for f in faces))
    assert np.mean(orc) - np.mean(tot) < 250


def test_cpp():
    import cpprun
    exe = cpprun.compile_cpp(HERE.parent / "code" / "zany_exam.cpp")
    out = subprocess.run([str(exe), "1500", "0.8"], capture_output=True, text=True, check=True).stdout
    vals = dict(kv.split("=") for kv in out.split())
    assert abs(float(vals["round_robin"]) - 5500) < 30 and 6800 < float(vals["ucb"]) < float(vals["oracle"])


def test_extensions():
    assert abs(Z.mean_tail_exact(3) - 0.22) < 1e-12                       # 数格子：220 / 1000
    assert abs(Z.mean_tail_exact(3, 8) - 0.084) < 1e-12                   # 84 / 1000
    assert Z.mean_tail_exact(50) < 1e-3
    n, faces, mu = Z.draw_faces(np.random.default_rng(4), 300, "loguniform")
    a = Z.play(Z.make_ucb(0.8), n, faces, np.random.default_rng(5))
    b = Z.play(Z.make_ucb_fixed(0.8), n, faces, np.random.default_rng(5))
    assert abs((a - b).mean()) < 30                                       # 剩余次数这一项只值几分
