"""100 天里每天来 1 个机器人；每天每有 4 个机器人，就多来 1 个机器人、生产 1 件产品。只用来核对页面里的手算。"""


def run(days=100, receive_first=True):
    """返回 (机器人数, 产品数, 每天的记录)。receive_first：当天先收到 1 个，再按 ⌊R/4⌋ 奖励。"""
    R = P = 0
    hist = []
    for _ in range(days):
        if receive_first:
            R += 1
        g = R // 4
        R += g
        P += g
        if not receive_first:
            R += 1
        hist.append((R, g, P))
    return R, P, hist


def approx(days=100, start_day=12):
    """从第 start_day 天的精确值出发，用 R + 3.5 每天乘 1.25 估算。"""
    R, _, hist = run(start_day)
    return (R + 3.5) * 1.25 ** (days - start_day) - 3.5 - days
