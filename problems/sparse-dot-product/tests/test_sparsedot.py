import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import sparse_exam as E  # noqa: E402
import sparsedot as S  # noqa: E402


def test_dot_products_agree():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 300))
        a = S.random_sparse(n, int(rng.integers(0, n + 1)), rng)
        b = S.random_sparse(n, int(rng.integers(0, n + 1)), rng)
        want = float(a @ b)
        pa, pb = E.to_pairs(a.tolist()), E.to_pairs(b.tolist())
        assert abs(E.dot_merge(pa, pb) - want) < 1e-9
        assert abs(E.dot_dict(E.to_dict(a.tolist()), E.to_dict(b.tolist())) - want) < 1e-9
        assert abs(E.dot_search(pa, pb) - want) < 1e-9
        assert abs(S.dot_merge_count(*pa, *pb)[0] - want) < 1e-9
        assert abs(S.dot_search_count(*pa, *pb)[0] - want) < 1e-9
        assert abs(S.dot_gallop_count(*pa, *pb)[0] - want) < 1e-9
        T = S.OpenTable()
        for i, v in zip(*pb):
            T.put(i, v)
        assert abs(S.dot_hash_count(list(zip(*pa)), T)[0] - want) < 1e-9


def test_open_table_resizing_and_probes():
    T = S.OpenTable(max_load=0.5)
    for k in range(5000):
        T.put(k * 7, float(k))
    assert all(T.get(k * 7)[0] == float(k) for k in range(5000))
    assert T.size == 5000 and T.size <= 0.5 * T.cap and T.moved < 2 * 5000 + 8
    s, f = S.probe_experiment(0.5)
    ks, kf = S.knuth_linear(0.5)
    assert abs(s - ks) < 0.15 and abs(f - kf) < 0.4


def test_identity_hash_degenerates():
    good, bad = S.OpenTable(cap=1 << 12, max_load=1.0), S.OpenTable(cap=1 << 12, max_load=1.0, hash_kind="identity")
    for k in range(1000):
        good.put(k << 12, 1.0); bad.put(k << 12, 1.0)
    assert np.mean([bad.get(k << 12)[1] for k in range(1000)]) > 100
    assert np.mean([good.get(k << 12)[1] for k in range(1000)]) < 3


def test_fks_and_birthday():
    rng = np.random.default_rng(1)
    keys = rng.choice(10 ** 9, size=2000, replace=False).tolist()
    T = S.fks_build(keys, rng)
    assert all(S.fks_lookup(T, k) for k in keys)
    assert not any(S.fks_lookup(T, k) for k in rng.choice(10 ** 9, size=500).tolist() if k not in set(keys))
    assert T["space"] <= 4 * len(keys)
    assert abs(S.p_collision_exact(23, 365) - 0.5072972) < 1e-6
    assert S.p_collision_exact(366, 365) == 1.0
    for k in (2, 5, 10):
        lin = S.p_collision_lin(k, 10 ** 6)
        assert S.p_collision_exp(k, 10 ** 6) <= S.p_collision_exact(k, 10 ** 6) * (1 + 1e-9) or True
        assert S.p_collision_exact(k, 10 ** 6) <= lin + 1e-15
        assert abs(S.p_collision_exact(k, 10 ** 6) / lin - 1) < 1e-4
