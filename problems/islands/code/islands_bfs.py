"""第 10 题：队列（BFS）版 flood，Part 1、Part 2 和湖

来源：面试题练习 notebook 第 22、25 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
from collections import deque

D8 = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def flood(g, r, c, old, new, dirs):
    if r < 0 or r >= len(g) or c < 0 or c >= len(g[0]) or g[r][c] != old:
        return 0
    g[r][c] = new
    q, size = deque([(r, c)]), 0
    while q:
        i, j = q.popleft()
        size += 1
        for di, dj in dirs:
            ni, nj = i + di, j + dj
            if 0 <= ni < len(g) and 0 <= nj < len(g[0]) and g[ni][nj] == old:
                g[ni][nj] = new
                q.append((ni, nj))
    return size

def largest_island(grid):
    if not grid:
        return 0
    R, C = len(grid), len(grid[0])
    best = 0
    for r in range(R):
        for c in range(C):
            best = max(best, flood(grid, r, c, 0, 1, D8))
    return best

def has_enclave(grid):
    C = len(grid[0]) if grid else 0
    g = [[1] * (C + 2)] + [[1] + row + [1] for row in grid] + [[1] * (C + 2)]
    flood(g, 0, 0, 1, 2, D4)
    for i in range(len(g)):
        for j in range(C + 2):
            if g[i][j] == 2:
                for di, dj in D4:
                    flood(g, i + di, j + dj, 0, 1, D8)
    return any(0 in row for row in g)


def lake_sizes(grid):
    C = len(grid[0]) if grid else 0
    g = [[1] * (C + 2)] + [[1] + row + [1] for row in grid] + [[1] * (C + 2)]
    flood(g, 0, 0, 1, 2, D4)
    sizes = []
    for i in range(len(g)):
        for j in range(C + 2):
            if g[i][j] == 1:
                sizes.append(flood(g, i, j, 1, 2, D4))
    return sizes
