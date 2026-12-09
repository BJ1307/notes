"""第 10 题 岛屿与飞地：完整版（递归 flood，Part 1、Part 2 和所有变体）

来源：面试题练习 notebook 第 28 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
import sys
sys.setrecursionlimit(10**7)

D8 = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def flood(g, i, j, old, new, dirs, cells=None):
    if i < 0 or i >= len(g) or j < 0 or j >= len(g[0]) or g[i][j] != old:
        return 0
    g[i][j] = new
    if cells is not None:
        cells.append((i, j))
    size = 1
    for di, dj in dirs:
        size += flood(g, i + di, j + dj, old, new, dirs, cells)
    return size


# Part 1：最大岛屿的大小
def largest_island(grid):
    if not grid:
        return 0
    R, C = len(grid), len(grid[0])
    best = 0
    for r in range(R):
        for c in range(C):
            best = max(best, flood(grid, r, c, 0, 1, D8))
    return best


# Part 1 变体：最大岛屿的坐标
def largest_island_cells(grid):
    best = []
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            cells = []
            flood(grid, r, c, 0, 1, D8, cells)
            if len(cells) > len(best):
                best = cells
    return sorted(best)


# Part 2：是否存在飞地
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


# Part 2 变体：每座飞地的坐标
def enclave_islands(grid):
    C = len(grid[0]) if grid else 0
    g = [[1] * (C + 2)] + [[1] + row + [1] for row in grid] + [[1] * (C + 2)]
    flood(g, 0, 0, 1, 2, D4)
    for i in range(len(g)):
        for j in range(C + 2):
            if g[i][j] == 2:
                for di, dj in D4:
                    flood(g, i + di, j + dj, 0, 1, D8)
    islands = []
    for i in range(len(g)):
        for j in range(C + 2):
            if g[i][j] == 0:
                cells = []
                flood(g, i, j, 0, 1, D8, cells)
                islands.append(sorted((r - 1, c - 1) for r, c in cells))
    return islands


# 湖：每个湖的大小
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
