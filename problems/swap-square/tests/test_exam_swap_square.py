import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_swap_square", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import swap as S  # noqa: E402


def swap_once(s, rng):
    while True:
        i, j = sorted(rng.choice(len(s), 2, replace=False))
        if s[i] != s[j]:
            t = list(s); t[i], t[j] = t[j], t[i]
            return "".join(t)


def test_exam_versions(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    cases = [(12345, 9250771041), (14325, 2950771041)]
    for _ in range(200):
        a = int(rng.integers(10, 10**7))
        if len(set(str(a))) < 2 or len(set(str(a * a))) < 2:
            continue
        x, y = swap_once(str(a), rng), swap_once(str(a * a), rng)
        if x[0] != "0":
            cases.append((int(x), int(y)))
    big = 98765432101234567                              # 17 位，平方超过 64 位
    cases.append((int(swap_once(str(big), rng).lstrip("0") or "0"), int(swap_once(str(big * big), rng))))
    lines = []
    for x, y in cases:
        want = S.recover(x, y)
        assert exam.recover(x, y) == want
        lines.append(f"{x} {y}")
    out = subprocess.run([str(exe)], input="\n".join(lines), capture_output=True, text=True, check=True).stdout.splitlines()
    for (x, y), o in zip(cases, out):
        want = S.recover(x, y)
        assert (o.split()[0] == "-1") if want == -1 else (o.split() == [str(want[0]), str(want[1])])
