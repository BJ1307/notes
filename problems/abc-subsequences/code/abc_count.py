"""第 34 题：数字符串里有多少个下标三元组 i < j < k，使 s[i]='a'、s[j]='b'、s[k]='c'。

- brute          ：三重循环，O(n^3)，用来对照
- by_middle      ：朋友的方法：对每个 b，(前面 a 的个数) × (后面 c 的个数)，用前缀、后缀两个数组，O(n) 时间 O(n) 空间
- by_middle_two_pass：同一个公式，先数出 c 的总数，再扫一遍边走边减，O(n) 时间 O(1) 空间，但要扫两遍
- counters       ：面试官的方法：一次扫描，三个计数器 A、AB、ABC，O(n) 时间 O(1) 空间
- counters_trace ：同上，记录每一步三个计数器的值
- count_pattern  ：推广到任意模式串 t（LeetCode 115），dp[j] 从后往前更新
- summarize / merge：把字符串切成几段分别统计，再合并（可以并行）
"""
from itertools import combinations


def brute(s):
    """枚举所有 i < j < k。"""
    return sum(1 for i, j, k in combinations(range(len(s)), 3) if s[i] == "a" and s[j] == "b" and s[k] == "c")


def by_middle(s):
    """对每个位置 j 上的 b：前面 a 的个数 × 后面 c 的个数，求和。"""
    n = len(s)
    a_before = [0] * n           # a_before[j] = s[0..j-1] 里 a 的个数
    c_after = [0] * n            # c_after[j]  = s[j+1..n-1] 里 c 的个数
    for j in range(1, n):
        a_before[j] = a_before[j - 1] + (s[j - 1] == "a")
    for j in range(n - 2, -1, -1):
        c_after[j] = c_after[j + 1] + (s[j + 1] == "c")
    return sum(a_before[j] * c_after[j] for j in range(n) if s[j] == "b")


def by_middle_two_pass(s):
    """同一个公式，不要数组：第一遍数出 c 的总数，第二遍从左往右走，遇到 c 就把"后面的 c"减 1。"""
    c_after = s.count("c")
    a_before = total = 0
    for ch in s:
        if ch == "a":
            a_before += 1
        elif ch == "b":
            total += a_before * c_after
        elif ch == "c":
            c_after -= 1
    return total


def counters(s):
    """一次扫描。A = 已经看过的 a 的个数；AB = 已经看过的 "ab" 子序列个数；ABC = 已经看过的 "abc" 子序列个数。"""
    A = AB = ABC = 0
    for ch in s:
        if ch == "a":
            A += 1               # 新的 a 自己就是一个 "a"
        elif ch == "b":
            AB += A              # 新的 b 可以接在前面任何一个 a 后面
        elif ch == "c":
            ABC += AB            # 新的 c 可以接在前面任何一个 "ab" 后面
    return ABC


def counters_trace(s):
    """每读一个字符后 (位置, 字符, A, AB, ABC)。"""
    A = AB = ABC = 0
    rows = []
    for i, ch in enumerate(s):
        if ch == "a":
            A += 1
        elif ch == "b":
            AB += A
        elif ch == "c":
            ABC += AB
        rows.append((i, ch, A, AB, ABC))
    return rows


def count_pattern(s, t):
    """s 里有多少个子序列等于 t。dp[j] = 已读部分里 t[:j] 作为子序列出现的次数，dp[0] = 1。
    读到字符 ch 时，对所有 t[j-1] == ch 的 j，dp[j] += dp[j-1]；j 必须从大到小更新，
    否则同一个字符会被用两次（比如 t = "aa"）。"""
    dp = [1] + [0] * len(t)
    for ch in s:
        for j in range(len(t), 0, -1):
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[len(t)]


def count_pattern_wrong_order(s, t):
    """错误示范：j 从小到大更新。t 里没有重复字母时结果一样，有重复字母时会多算。"""
    dp = [1] + [0] * len(t)
    for ch in s:
        for j in range(1, len(t) + 1):
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[len(t)]


def summarize(s):
    """一段字符串的"摘要"：a、b、c、ab、bc、abc 各有几个（都是子序列个数）。"""
    a = b = c = ab = bc = abc = 0
    for ch in s:
        if ch == "a":
            a += 1
        elif ch == "b":
            ab += a; b += 1
        elif ch == "c":
            abc += ab; bc += b; c += 1
    return (a, b, c, ab, bc, abc)


def merge(x, y):
    """左段摘要 x、右段摘要 y 合并成整段的摘要。跨两段的 abc 有两种：ab 在左、c 在右；a 在左、bc 在右。"""
    a1, b1, c1, ab1, bc1, abc1 = x
    a2, b2, c2, ab2, bc2, abc2 = y
    return (a1 + a2, b1 + b2, c1 + c2,
            ab1 + ab2 + a1 * b2,
            bc1 + bc2 + b1 * c2,
            abc1 + abc2 + ab1 * c2 + a1 * bc2)


def max_count(n):
    """长度为 n 的字符串最多有几个 abc：a、b、c 的个数尽量平均、按 a…ab…bc…c 排列。"""
    q, r = divmod(n, 3)
    parts = sorted([q + (i < r) for i in range(3)])
    return parts[0] * parts[1] * parts[2]
