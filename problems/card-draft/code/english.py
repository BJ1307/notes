"""英文版：15 张数字牌（红、蓝、黄 × 1–5）。第 2 问开局前从 9 张奖励卡里选 3 张；第 3 问奖励卡洗进牌堆。
精确计算和模拟在 english.cpp 里，这里是调用和整理结果的函数。"""
import subprocess
from itertools import combinations

import numpy as np

BONUS = ["集齐蓝 1–5（+25）", "集齐数字 1–5（+20）", "三张 4 全有（+10）", "只有一张 4（+10）", "2 多于 4（+10）",
         "只有一张黄牌（+10）", "每张 1 +4", "每张红 +3", "每种颜色最小的再算一次"]
SHORT = ["蓝 1–5", "1–5", "三张 4", "一张 4", "2 多于 4", "一张黄", "每张 1", "每张红", "最小翻倍"]
COLORS = ["红", "蓝", "黄"]


def card_name(c):
    return f"{COLORS[c // 5]}{c % 5 + 1}" if c < 15 else SHORT[c - 15]


def bonus(b, nums):
    """奖励卡 b 在手里的数字牌 nums（一组 0..14）上的得分，和 C++ 一致。"""
    cnt = [0] * 6; col = [0] * 3; mn = [9] * 3; blue = set()
    for c in nums:
        n, k = c % 5 + 1, c // 5
        cnt[n] += 1; col[k] += 1; mn[k] = min(mn[k], n)
        if k == 1:
            blue.add(n)
    return [25 * (blue == {1, 2, 3, 4, 5}), 20 * all(cnt[1:6]), 10 * (cnt[4] == 3), 10 * (cnt[4] == 1),
            10 * (cnt[2] > cnt[4]), 10 * (col[2] == 1), 4 * cnt[1], 3 * col[0],
            sum(mn[k] for k in range(3) if col[k])][b]


def run_all(exe):
    """84 种选法各自的最优期望（精确动态规划）。"""
    out = subprocess.run([str(exe), "all"], capture_output=True, text=True, check=True).stdout
    return {tuple(int(x) for x in l.split()[:3]): float(l.split()[3]) for l in out.strip().splitlines()}


def run_dist(exe, triple, games, seed):
    """按某种选法的最优策略玩 games 局：返回精确期望、每局得分、每局留下的牌（15 位掩码）。"""
    out = subprocess.run([str(exe), "dist", *map(str, triple), str(games), str(seed)], capture_output=True, text=True, check=True).stdout
    lines = out.strip().splitlines()
    a = np.array([[int(x) for x in l.split()] for l in lines[1:]], dtype=int).reshape(-1, 2)
    return float(lines[0].split()[1]), a[:, 0], a[:, 1]


def run_deck(exe, policy, games, seed):
    """第 3 问：奖励卡在牌堆里。返回每局得分。"""
    out = subprocess.run([str(exe), "deck", policy, str(games), str(seed)], capture_output=True, text=True, check=True).stdout
    return np.array([int(x) for x in out.split()])


def triples():
    return list(combinations(range(9), 3))
