"""100 天里每天来 1 个机器人；每天每有 4 个机器人，就多来 1 个机器人、生产 1 件产品。只用来核对页面里的手算。"""


def run(days=100, receive_first=True, k=4):
    """返回 (机器人数, 产品数, 每天的记录)。receive_first：当天先收到 1 个，再按 ⌊R/k⌋ 奖励。"""
    R = P = 0
    hist = []
    for _ in range(days):
        if receive_first:
            R += 1
        g = R // k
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


def bracket(days=100, start_day=12):
    """严格的上下界：每天取整损失在 0 到 3/4 之间。
    不损失：R + 5 每天乘 1.25（上界）；损失 3/4：R + 2 每天乘 1.25（下界）。返回产品数的 (下界, 上界)。"""
    R, _, _ = run(start_day)
    g = 1.25 ** (days - start_day)
    return (R + 2) * g - 2 - days, (R + 5) * g - 5 - days


def approx_k(k=3, days=100, start_day=12):
    """每 k 个多来 1 个：增长率 a = (k + 1)/k，取整平均少 (k − 1)/(2k)，R + c 每天乘 a，c = (a − (k − 1)/(2k))/(a − 1)。"""
    R, _, _ = run(start_day, k=k)
    a = (k + 1) / k
    c = (a - (k - 1) / (2 * k)) / (a - 1)
    return (R + c) * a ** (days - start_day) - c - days
