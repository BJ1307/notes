import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import cards as C  # noqa: E402
import cpprun  # noqa: E402

K910 = lambda h: tuple(sorted(c for c, v in h.items() if v in (9, 10)))        # noqa: E731
D910 = lambda h: C.certain_pair(h, {9, 10})                                      # noqa: E731


def test_cpp_counts_match():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "consistent.cpp")
    rng = np.random.default_rng(1)
    for kind, vals in ((0, C.BASE), (1, C.DISTINCT)):
        for _ in range(10):
            perm = list(rng.permutation(vals))
            obs = {(0, c): abs(perm[0] - perm[c]) for c in range(1, 7)}
            obs[(1, 2)] = abs(perm[1] - perm[2])
            inp = f"{kind} {len(obs)}\n" + "\n".join(f"{i} {j} {d}" for (i, j), d in obs.items()) + "\n"
            out = int(subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout)
            assert out == len(C.consistent(obs, vals))


def test_reflection_is_unresolvable():
    rng = np.random.default_rng(2)
    perm = list(rng.permutation(C.DISTINCT))
    obs = {(i, j): abs(perm[i] - perm[j]) for i in range(13) for j in range(i + 1, 13)}   # 全部 78 对都比
    hyps = C.consistent(obs, C.DISTINCT)
    assert len(hyps) == 2 and all(h[c] + g[c] == 14 for h, g in [hyps] for c in h)


def test_base_game_procedures():
    res = C.simulate(C.BASE, D910, games=300, seed=3, key=K910)
    n = np.array([r[0] for r in res])
    assert all(r[3][r[2][0]] * r[3][r[2][1]] == 90 for r in res)                  # 一定拿到 9 和 10
    assert 10.5 < n.mean() < 12 and n.max() <= 15
    ref_small = [r[0] for r in res if r[1] in (0, 1, 2, 3, 4, 10)]
    assert max(ref_small) <= 12                                                     # 参照牌不在中间时最多 12 次


def test_distinct_strategies():
    T = {frozenset({12, 13}), frozenset({1, 2})}
    res = C.simulate(C.DISTINCT, lambda h: C.certain_pair_reflect(h, T), games=200, seed=4,
                     key=lambda h: (tuple(sorted(c for c, v in h.items() if v in (1, 2))), tuple(sorted(c for c, v in h.items() if v in (12, 13)))))
    prods = {r[3][r[2][0]] * r[3][r[2][1]] for r in res}
    assert prods == {2, 156}
