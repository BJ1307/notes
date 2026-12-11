import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import dice as D  # noqa: E402
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_dice_game", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    G = D.DiceGame()
    rng = np.random.default_rng(0)
    sets = [[[1, 4, 4], [2], [3]], [[1, 2], [1]], [[2, 4, 9], [1, 6, 8], [3, 5, 7]]]
    sets += [[list(map(int, rng.integers(1, 10, rng.integers(1, 7)))) for _ in range(rng.integers(2, 6))] for _ in range(60)]
    for dice in sets:
        want = (G.win_probability(dice[0], dice[1]), G.alice_has_advantage(dice), G.alice_win_probability(dice), G.winner(dice))
        got = (exam.win_probability(dice[0], dice[1]), exam.alice_has_advantage(dice), exam.alice_win_probability(dice), exam.winner(dice))
        assert abs(got[0] - want[0]) < 1e-12 and got[1] == want[1] and abs(got[2] - want[2]) < 1e-12 and got[3] == want[3]
        inp = f"{len(dice)}\n" + "\n".join(f"{len(d)} " + " ".join(map(str, d)) for d in dice)
        out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split()
        assert abs(float(out[0]) - want[0]) < 1e-9 and bool(int(out[1])) == want[1] and abs(float(out[2]) - want[2]) < 1e-9 and out[3] == want[3]
