"""第 365 题的核对：Boyer–Moore 投票、验证、超过 n/3、按位投票、随机抽样。"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from majority_exam import majority_bits, majority_checked, majority_element, over_third  # noqa: E402


def trace(nums):
    """逐步记录 (当前数, 候选, 计数)。"""
    candidate, count, rows = None, 0, []
    for x in nums:
        if count == 0:
            candidate = x
        count += 1 if x == candidate else -1
        rows.append((x, candidate, count))
    return rows


def segments(nums):
    """按“计数归零”切段，返回每段的 (起点, 终点, 候选, 段内候选次数, 段内其他数次数)。"""
    out, start, candidate, count, c_cnt = [], 0, None, 0, 0
    for i, x in enumerate(nums):
        if count == 0:
            candidate, start, c_cnt = x, i, 0
        if x == candidate:
            count += 1; c_cnt += 1
        else:
            count -= 1
        if count == 0 or i == len(nums) - 1:
            out.append((start, i, candidate, c_cnt, i - start + 1 - c_cnt))
    return out


def random_array(n, rng, with_majority=True, low=-5, high=5):
    if with_majority:
        m = int(rng.integers(low, high + 1))
        k = n // 2 + 1 + int(rng.integers(0, max(1, n - n // 2 - 1)))
        k = min(k, n)
        rest = rng.integers(low, high + 1, n - k)
        arr = np.concatenate([np.full(k, m), rest])
    else:
        arr = rng.integers(low, high + 1, n)
    rng.shuffle(arr)
    return [int(v) for v in arr]


def brute_majority(nums):
    c, k = Counter(nums).most_common(1)[0] if nums else (None, 0)
    return c if 2 * k > len(nums) else None


def brute_third(nums):
    return sorted(v for v, k in Counter(nums).items() if 3 * k > len(nums))


def compare(trials=3000, seed=0):
    rng = np.random.default_rng(seed)
    bad = {"投票": 0, "投票加验证": 0, "按位投票": 0, "超过 n/3": 0}
    for t in range(trials):
        n = int(rng.integers(1, 40))
        a = random_array(n, rng, with_majority=True, low=-2 ** 31, high=2 ** 31 - 1) if t % 3 == 0 else random_array(n, rng, with_majority=(t % 3 == 1))
        truth = brute_majority(a)
        if truth is not None:
            bad["投票"] += majority_element(a) != truth
            bad["按位投票"] += majority_bits(a) != truth
        bad["投票加验证"] += majority_checked(a) != truth
        bad["超过 n/3"] += sorted(over_third(a)) != brute_third(a)
    return bad


def randomized_tries(nums, reps=20000, seed=1):
    """随机抽一个下标，数一遍是不是多数，不是就重抽。返回平均抽了几次。"""
    rng = np.random.default_rng(seed)
    n = len(nums)
    arr = np.array(nums)
    counts = Counter(nums)
    tries = []
    for _ in range(reps):
        k = 0
        while True:
            k += 1
            if counts[int(arr[rng.integers(n)])] * 2 > n:
                break
        tries.append(k)
    return float(np.mean(tries))
