"""三个盒子：两红、两黄、一红一黄，标签全贴错。只从一个盒子摸一个球。只用来核对页面里的手算。"""
from itertools import permutations

CONTENTS = ("RR", "YY", "RY")
LABELS = ("RR", "YY", "RY")


def wrong_arrangements():
    """所有“每个标签都不对”的放法：label -> 真实内容。"""
    out = []
    for perm in permutations(CONTENTS):
        assign = dict(zip(LABELS, perm))
        if all(assign[l] != l for l in LABELS):
            out.append(assign)
    return out


def works(label_choice):
    """从贴着 label_choice 标签的盒子摸一个球，能不能总是确定全部内容。"""
    arrs = wrong_arrangements()
    for color in "RY":
        consistent = [a for a in arrs if color in a[label_choice]]
        if len({tuple(sorted(a.items())) for a in consistent}) > 1:
            return False
    return True


def success_probability(label_choice):
    """两种放法等可能、从盒子里随机摸一个球：摸完以后能唯一确定全部内容的概率。"""
    arrs = wrong_arrangements()
    total = 0.0
    for a in arrs:
        box = a[label_choice]
        for color in box:  # 盒里两个球各 1/2
            consistent = [b for b in arrs if color in b[label_choice]]
            total += (1 / len(arrs)) * 0.5 * (len(consistent) == 1)
    return total
