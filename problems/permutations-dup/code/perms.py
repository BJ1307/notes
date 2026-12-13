"""全排列：回溯的节点数、有重复元素时的个数、两种去重写法、下一个排列。只用来核对页面里的手算。"""
from collections import Counter
from math import factorial, prod


def tree_nodes(n):
    """回溯树的节点数：第 k 层有 n!/(n − k)! 个（已经选了 k 个的有序前缀），k = 0…n。"""
    return sum(factorial(n) // factorial(n - k) for k in range(n + 1))


def tree_nodes_unique(nums):
    """按“不同的值”分支时的节点数：第 k 层 = 长度 k 的不同前缀个数。"""
    from itertools import permutations
    n = len(nums)
    return sum(len({p[:k] for p in permutations(nums)}) for k in range(n + 1))


def count_unique(nums):
    """有重复元素时不同排列的个数 n!/∏ mᵢ!。"""
    return factorial(len(nums)) // prod(factorial(m) for m in Counter(nums).values())


def sort_skip(nums):
    """另一种去重写法：排序后，相同的值必须按从左到右的顺序使用。"""
    nums = sorted(nums)
    result, path, used = [], [], [False] * len(nums)

    def backtrack():
        if len(path) == len(nums):
            result.append(path[:])
            return
        for i in range(len(nums)):
            if used[i] or (i > 0 and nums[i] == nums[i - 1] and not used[i - 1]):
                continue
            used[i] = True
            path.append(nums[i])
            backtrack()
            path.pop()
            used[i] = False

    backtrack()
    return result


def next_permutation(a):
    """原地变成字典序的下一个排列；已经是最后一个时返回 False。重复元素自动只出现一次。"""
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        return False
    j = len(a) - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return True


def all_by_next(nums):
    a = sorted(nums)
    out = [a[:]]
    while next_permutation(a):
        out.append(a[:])
    return out
