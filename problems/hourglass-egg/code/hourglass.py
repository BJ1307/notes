"""两个沙漏（a 分钟、b 分钟）能量出哪些时间段，以及最早什么时候能量完。

状态：每个沙漏上半部分还剩多少沙（分钟）。上半部分有沙就在漏；漏完的那一刻叫一个“事件”。
只能在事件发生的时刻（以及开始时刻 0）翻沙漏、放鸡蛋、拿鸡蛋，因为别的时刻我们不知道过了多久。
翻一个沙漏：上半部分的沙变成 容量 − 原来的量。"""
from itertools import product


def step(tops, caps):
    """从当前时刻走到下一个事件：返回 (经过的时间, 新的上半部分沙量)。没有沙漏在漏时返回 None。"""
    running = [x for x in tops if x > 0]
    if not running:
        return None
    dt = min(running)
    return dt, tuple(max(0, x - dt) for x in tops)


def intervals(a=4, b=7, tmax=30):
    """枚举所有翻法（每个事件时刻选择翻哪些），收集每条路径上的事件时刻。
    返回 dict：时长 d → 最早的 (开始, 结束)，使同一条路径上开始和结束都是事件时刻、结束 − 开始 = d。"""
    caps = (a, b)
    best = {}

    def go(t, tops, events):
        for i, e in enumerate(events):           # 新事件 t 和之前所有事件配对
            d = t - e
            if d > 0 and (d not in best or t < best[d][1]):
                best[d] = (e, t)
        for flips in product((0, 1), repeat=2):
            new = tuple(caps[i] - tops[i] if flips[i] else tops[i] for i in range(2))
            nxt = step(new, caps)
            if nxt is None:
                continue
            dt, after = nxt
            if t + dt <= tmax:
                go(t + dt, after, events + [t])

    go(0, (0, 0), [])
    return best


def simulate(plan, a=4, b=7):
    """按计划执行：plan 是 [(时刻, 要翻的沙漏集合)]，检查每个时刻确实是事件时刻，返回事件时刻列表。"""
    caps = (a, b)
    tops, t, events = (0, 0), 0, [0]
    plan = dict(plan)
    while True:
        flips = plan.get(t, set())
        tops = tuple(caps[i] - tops[i] if i in flips else tops[i] for i in range(2))
        nxt = step(tops, caps)
        if nxt is None or t >= max(plan):
            return events
        dt, tops = nxt
        t += dt
        events.append(t)


# 本题的做法：0 分钟同时翻两个、放鸡蛋；4 分钟翻 4 分钟沙漏；7 分钟翻 7 分钟沙漏；8 分钟再翻 7 分钟沙漏；9 分钟拿出鸡蛋
PLAN = [(0, {0, 1}), (4, {0}), (7, {1}), (8, {1}), (9, set())]
