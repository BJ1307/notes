"""第 10 题 Part 1：显式栈版

来源：面试题练习 notebook 第 10 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
def largest_island(grid):
    if not grid:
        return 0
    R, C = len(grid), len(grid[0])
    best = 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] != 0:
                continue
            grid[r][c] = 1
            stack, size = [(r, c)], 0
            while stack:
                i, j = stack.pop()
                size += 1
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < R and 0 <= nj < C and grid[ni][nj] == 0:
                            grid[ni][nj] = 1
                            stack.append((ni, nj))
            best = max(best, size)
    return best
