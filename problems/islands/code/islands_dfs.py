"""第 10 题 Part 1：递归 DFS 版（嵌套函数）

来源：面试题练习 notebook 第 16 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
import sys
sys.setrecursionlimit(10**7)

def largest_island(grid):
    if not grid:
        return 0
    R, C = len(grid), len(grid[0])

    def dfs(i, j):
        if i < 0 or i >= R or j < 0 or j >= C or grid[i][j] != 0:
            return 0
        grid[i][j] = 1
        size = 1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                size += dfs(i + di, j + dj)
        return size

    best = 0
    for r in range(R):
        for c in range(C):
            best = max(best, dfs(r, c))
    return best
