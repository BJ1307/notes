"""考场版：只要把角和边上 8 格的落点列出来。格子用 (行, 列)，0 到 3。"""
moves = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
nb = lambda r, c: sorted((r + a, c + b) for a, b in moves if 0 <= r + a < 4 and 0 <= c + b < 4)
for corner in [(0, 0), (3, 3), (0, 3), (3, 0)]:
    print("角", corner, "→", nb(*corner))
edge = [(0, 1), (0, 2), (1, 0), (2, 0), (1, 3), (2, 3), (3, 1), (3, 2)]
for e in edge:
    print("边", e, "→ 边上的落点", [x for x in nb(*e) if x in edge])
