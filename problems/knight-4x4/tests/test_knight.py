import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import knight as K  # noqa: E402
import cpprun  # noqa: E402


def test_proof_facts():
    cs = K.corner_structure()
    assert cs[(0, 0)] == cs[(3, 3)] == [(1, 2), (2, 1)] and cs[(0, 3)] == cs[(3, 0)] == [(1, 1), (2, 2)]
    comps, adj = K.edge_cycles()
    assert len(comps) == 2 and all(len(c) == 4 for c in comps) and all(len(v) == 2 for v in adj.values())
    assert K.count_paths(4, 4) == 0 and K.count_paths(3, 4) == 16
    tour = K.warnsdorff(5, 5)
    assert len(set(tour)) == 25


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "knight.cpp"))
    assert subprocess.run([str(exe), "4", "4"], capture_output=True, text=True, check=True).stdout.split() == ["4", "4", "0"]
    assert subprocess.run([str(exe), "5", "5"], capture_output=True, text=True, check=True).stdout.split() == ["5", "5", "1728"]
