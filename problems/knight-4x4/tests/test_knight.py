import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import knight as K  # noqa: E402


def test_proof_facts():
    cs = K.corner_structure()
    assert cs[(0, 0)] == cs[(3, 3)] == [(1, 2), (2, 1)] and cs[(0, 3)] == cs[(3, 0)] == [(1, 1), (2, 2)]
    comps, adj = K.edge_cycles()
    assert len(comps) == 2 and all(len(c) == 4 for c in comps) and all(len(v) == 2 for v in adj.values())
    assert K.count_paths(4, 4) == 0 and K.count_paths(3, 4) == 16
    tour = K.warnsdorff(5, 5)
    assert len(set(tour)) == 25
    centre = [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert all(w not in centre for v in centre for w in K.neighbors(*v))


def test_counts():
    assert K.count_paths(5, 5) == 1728
    assert K.count_paths(4, 5) == 164 and K.count_paths(4, 5, closed=True) == 0


def test_extensions():
    assert all(K.outer_inner_check(n) for n in range(3, 9))
    p = K.longest_path()
    assert len(p) == 15 and len(set(p)) == 15
    assert all(b in K.neighbors(*a) for a, b in zip(p, p[1:]))
