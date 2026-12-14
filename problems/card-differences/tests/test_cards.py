import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import cards as C  # noqa: E402

K910 = lambda h: tuple(sorted(c for c, v in h.items() if v in (9, 10)))        # noqa: E731
D910 = lambda h: C.certain_pair(h, {9, 10})                                      # noqa: E731


def test_extensions():
    rp = C.reflect_pairs()
    for (a, b), (e, m) in rp.items():
        x, y = a - 7, b - 7
        assert abs(e - (49 + x * y)) < 1e-12 and m == 49 + x * y - 7 * abs(x + y)
    assert max(v[0] for v in rp.values()) == 79 and max(v[1] for v in rp.values()) == 48
    assert C.ref5_best_guess()[0][0] == 25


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
