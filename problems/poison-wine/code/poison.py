"""一瓶毒酒、10 只老鼠、一小时：二进制编号。只用来核对页面里的手算。"""
from itertools import product


def plan(bottles=1000, rats=10):
    """第 b 瓶（从 0 开始）给第 r 只老鼠喝，当且仅当 b 的二进制第 r 位是 1。"""
    assert bottles <= 2 ** rats
    return {b: [r for r in range(rats) if (b >> r) & 1] for b in range(bottles)}


def decode(dead, rats=10):
    return sum(1 << r for r in dead)


def check_all(bottles=1000, rats=10):
    p = plan(bottles, rats)
    return all(decode(p[b], rats) == b for b in range(bottles))


def max_bottles(rats=10, hours=1):
    """每只老鼠有 hours + 1 种结局（第几小时死，或活着）。"""
    return (hours + 1) ** rats
