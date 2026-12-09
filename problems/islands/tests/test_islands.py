"""第 10 题：金标准 Python 的例子、和"字面定义"暴力解对拍、四种写法互相一致、C++ 和 Python 逐项一致。"""
import random
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import examples as E  # noqa: E402
import islands as I  # noqa: E402
import islands_bfs as IB  # noqa: E402
import islands_dfs as ID  # noqa: E402
import islands_stack as IS  # noqa: E402

cp = lambda g: [r[:] for r in g]


def components(grid, land, dirs):
    """所有值为 land 的格子按 dirs 连通分成的块，每块是排好序的坐标列表，块按最小坐标排序。"""
    R = len(grid); C = len(grid[0]) if grid else 0
    seen, comps = set(), []
    for r in range(R):
        for c in range(C):
            if grid[r][c] != land or (r, c) in seen:
                continue
            q, comp = deque([(r, c)]), []
            seen.add((r, c))
            while q:
                i, j = q.popleft(); comp.append((i, j))
                for di, dj in dirs:
                    a, b = i + di, j + dj
                    if 0 <= a < R and 0 <= b < C and grid[a][b] == land and (a, b) not in seen:
                        seen.add((a, b)); q.append((a, b))
            comps.append(sorted(comp))
    return comps


def enclosed_by(A, B, R, C):
    """字面定义：从 A 出发、只走上下左右、不能踩 B 的格子，能不能走到网格外面。走不出去就是被 B 围住。"""
    Bs, seen = set(B), set(A)
    q = deque(A)
    while q:
        i, j = q.popleft()
        for di, dj in I.D4:
            a, b = i + di, j + dj
            if not (0 <= a < R and 0 <= b < C):
                return False
            if (a, b) not in Bs and (a, b) not in seen:
                seen.add((a, b)); q.append((a, b))
    return True


def brute(grid):
    R = len(grid); C = len(grid[0]) if grid else 0
    isl = components(grid, 0, I.D8)
    largest = max((len(x) for x in isl), default=0)
    first_max = next((x for x in isl if len(x) == largest), [])   # 扫描顺序里先遇到的最大岛 = 最小坐标最小的
    encl = [A for A in isl if any(enclosed_by(A, B, R, C) for B in isl if B is not A)]
    lakes = [w for w in components(grid, 1, I.D4)
             if not any(i in (0, R - 1) or j in (0, C - 1) for i, j in w)]
    return largest, first_max, encl, sorted(len(w) for w in lakes)


def rand_grid(rng):
    R, C = rng.randint(1, 11), rng.randint(1, 11)
    p = rng.choice([0.3, 0.45, 0.55, 0.7])
    return [[0 if rng.random() < p else 1 for _ in range(C)] for _ in range(R)]


def test_examples():
    for m in (I, IS, ID, IB):
        assert m.largest_island(cp(E.ex1)) == 8 and m.largest_island(cp(E.ex2)) == 16
        assert m.largest_island(cp(E.ex1_original)) == 7                 # 题目原文的 9 行例子按规则是 7
    assert len(I.largest_island_cells(cp(E.ex2))) == 16
    assert (I.has_enclave(E.ex1), I.has_enclave(E.ex2), IB.has_enclave(E.ex2)) == (False, True, True)
    assert I.enclave_islands(E.ex2) == [[(5, 4)]] and I.enclave_islands(E.ex1) == []
    assert I.lake_sizes(E.ex2) == [8] == IB.lake_sizes(E.ex2) and I.lake_sizes(E.ex1) == []


def test_edge_cases():
    assert I.largest_island([]) == 0 and I.largest_island([[]]) == 0 and I.largest_island([[1]]) == 0
    assert I.has_enclave([]) is False and I.has_enclave([[0]]) is False
    ring = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]            # 只有湖、没有湖心岛：不是飞地
    assert I.has_enclave(ring) is False and I.lake_sizes(ring) == [1]


def test_against_literal_definition():
    rng = random.Random(1)
    for _ in range(3000):
        g = rand_grid(rng)
        largest, first_max, encl, lakes = brute(g)
        assert I.largest_island(cp(g)) == largest
        assert I.largest_island_cells(cp(g)) == first_max
        assert I.has_enclave(cp(g)) == bool(encl)
        assert I.enclave_islands(cp(g)) == encl
        assert sorted(I.lake_sizes(cp(g))) == lakes


def test_four_versions_agree():
    rng = random.Random(2)
    for _ in range(2000):
        g = rand_grid(rng)
        v = {m.largest_island(cp(g)) for m in (I, IS, ID, IB)}
        assert len(v) == 1
        assert I.has_enclave(cp(g)) == IB.has_enclave(cp(g))
        assert I.lake_sizes(cp(g)) == IB.lake_sizes(cp(g))


def fmt(cells):
    return "".join(f"{i},{j};" for i, j in cells) or "-"


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    rng = random.Random(3)
    grids = [cp(E.ex1), cp(E.ex2), [[1]], [[0]]] + [rand_grid(rng) for _ in range(1500)]
    inp = [str(len(grids))]
    for g in grids:
        inp.append(f"{len(g)} {len(g[0])}"); inp += [" ".join(map(str, r)) for r in g]
    out = cpprun.run(exe, "\n".join(inp) + "\n").splitlines()
    assert len(out) == len(grids)
    for g, line in zip(grids, out):
        e = int(I.has_enclave(cp(g)))
        isl = I.enclave_islands(cp(g))
        lakes = I.lake_sizes(cp(g))
        want = " ".join([str(I.largest_island(cp(g))), str(I.largest_island(cp(g))), fmt(I.largest_island_cells(cp(g))),
                         str(e), str(e), "".join(fmt(c) + "|" for c in isl) or "-",
                         "".join(f"{s}," for s in lakes) or "-"])
        assert line == want


def test_cpp_demo_runs():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "islands.cpp")
    out = cpprun.run(exe)
    for line in out.splitlines():
        got, _, want = line.partition(" expected ")
        if line.startswith("enclave cell") or line.startswith("lake size"):
            assert got.split()[-1].strip("()") == want.split()[-1].strip("()") or got.endswith(want)
        else:
            assert got.split()[0] == want.split()[0], line
