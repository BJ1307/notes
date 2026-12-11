# 考场版：0 是陆地、1 是水；岛按 8 方向连通。用显式栈，不怕递归太深。
D8 = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def fill(g, i, j, old, new, dirs):
    """把和 (i, j) 连通、值为 old 的格子都改成 new，返回改了几格。"""
    if not (0 <= i < len(g) and 0 <= j < len(g[0])) or g[i][j] != old:
        return 0
    g[i][j] = new
    st, n = [(i, j)], 0
    while st:
        i, j = st.pop(); n += 1
        for di, dj in dirs:
            x, y = i + di, j + dj
            if 0 <= x < len(g) and 0 <= y < len(g[0]) and g[x][y] == old:
                g[x][y] = new; st.append((x, y))
    return n


def largest_island(grid):
    g = [row[:] for row in grid]                     # 不改输入
    return max((fill(g, r, c, 0, 1, D8) for r in range(len(g)) for c in range(len(g[0]) if g else 0)), default=0)


def has_enclave(grid):
    C = len(grid[0]) if grid else 0
    g = [[1] * (C + 2)] + [[1, *row, 1] for row in grid] + [[1] * (C + 2)]   # 外面包一圈水
    fill(g, 0, 0, 1, 2, D4)                          # 外海：从角上按 4 方向灌，标成 2
    for i in range(len(g)):
        for j in range(C + 2):
            if g[i][j] == 2:
                for di, dj in D4:                     # 碰到外海的岛整座沉掉
                    fill(g, i + di, j + dj, 0, 1, D8)
    return any(0 in row for row in g)                # 还剩陆地 = 有被围住的岛
