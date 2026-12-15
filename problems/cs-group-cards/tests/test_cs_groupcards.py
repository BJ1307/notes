import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import cs_groupcards as G


def test_pair_and_conditional_means():
    s = G.pair_stats()
    assert abs(s["E_hi"] - 202 / 3) < 1e-9 and abs(s["E_lo"] - 101 / 3) < 1e-9
    L, H = G.L_ALL, G.H_ALL
    buy, sell = L + H > 101, L + H < 101
    assert abs(H[buy].mean() - 84) < 1e-12 and abs(L[sell].mean() - 17) < 1e-12
    assert abs(H[sell].mean() - 50.5) < 1e-12 and abs(L[buy].mean() - 50.5) < 1e-12
    assert abs(G.fair_x(0) - 50.5) < 1e-9


def test_width_and_side_pot():
    x = G.fair_x(0)
    assert abs(G.edge_per_player(x, 0) - 33.414) < 1e-3
    w_opt = G.breakeven_width(60_000, 0, True)
    w_raw = G.breakeven_width(60_000, 0, False)
    assert 45 < w_opt < 55 and 55 < w_raw < 65
    x40 = G.fair_x(40)
    c = G.cond_means(x40, 40)
    assert 0.77 < c["p_keep_hi"] < 0.80 and 8 * x40 < G.naive_center(c["p_keep_hi"]) - 40


def test_round4_intervals():
    for d in range(2, 100):
        for b in (True, False):
            iv = G.round4_interval(d, b)
            v = G.round4_brute(d, b)
            if iv is None:
                assert len(v) == 0
            else:
                assert v.min() == iv[0] and v.max() == iv[1] and len(v) == iv[1] - iv[0] + 1


def test_winners_curse_and_sixths():
    rng = np.random.default_rng(1)
    z2 = np.sort(rng.standard_normal((200_000, 8)), axis=1)[:, 1].mean()
    assert abs(z2 + 0.852) < 0.01
    N = 100
    a = np.arange(1, N + 1); l, h = np.triu_indices(N, 1); l, h = a[l], a[h]
    b, s = l + h > N + 1, l + h < N + 1
    assert abs(h[b].mean() - 84) < 1e-9 and abs(l[s].mean() - 17) < 1e-9 and abs(l[b].mean() - 50.5) < 1e-9
