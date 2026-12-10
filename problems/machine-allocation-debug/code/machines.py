"""第 33 题：把任务分配给最少的机器（Python 版）。

- allocate_heap      ：标准解法，用 heapq（最小堆）找最早空闲的机器
- allocate_set_like  ：用"有序列表 + 二分"模拟 C++ 的 std::set，能打印每一步集合里有什么
- OrderedSetSim      ：一个小的有序集合模拟器，比较规则可以换（只比时间 / 先时间再编号），
                        用来演示 C++ set 的"等价就不插入"
- reconstructed_model：用上面的模拟器复刻重构出来的面试程序，可以逐个打开修复，
                        测试里拿它和 C++ 各阶段的输出对照
- validate / max_overlap / brute_force_min：检查答案、扫描线求最多同时进行的任务数、小规模暴力
"""
import heapq
import random
from bisect import bisect_left, insort
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    """一份任务：编号、开始时间、持续时间。占用左闭右开区间 [start, start + duration)。"""
    id: int
    start: int
    duration: int

    @property
    def end(self):
        return self.start + self.duration


def jobs_from(triples):
    """[(id, start, duration), ...] 变成 Job 列表。"""
    return [Job(*t) for t in triples]


# ---------------------------------------------------------------------------
# 标准解法
# ---------------------------------------------------------------------------
def allocate_heap(jobs):
    """按开始时间处理任务；堆里放 (下次空闲时间, 机器编号)，堆顶就是最早空闲的机器。
    返回 ({任务编号: 机器编号}, 机器数)。"""
    heap = []                                   # 每台已经创建的机器恰好一条 (空闲时间, 编号)
    machine_of = {}
    for job in sorted(jobs, key=lambda j: (j.start, j.id)):
        if heap and heap[0][0] <= job.start:    # 最早空闲的机器赶得上：复用它
            _, m = heapq.heappop(heap)
        else:                                   # 连最早空闲的都赶不上（或者还没有机器）：新开一台
            m = len(heap)                       # 每台机器在堆里恰好一条，所以堆的大小 = 已有机器数 = 新编号
        machine_of[job.id] = m
        heapq.heappush(heap, (job.end, m))      # 这台机器在 job.end 再次空闲
    return machine_of, len(heap)


def allocate_set_like(jobs, trace=False):
    """和 C++ 修好的版本一模一样的逻辑：states 是按 (空闲时间, 机器编号) 排好序的列表，
    第 0 个元素就是 set 的 begin()。trace=True 时记录处理完每个任务后集合里的内容。"""
    states = []                                 # 有序列表，元素是 (next_free_time, machine_id)
    machine_of, steps = {}, []
    next_id = 0
    for job in sorted(jobs, key=lambda j: (j.start, j.id)):
        if states and states[0][0] <= job.start:
            _, m = states.pop(0)                # 对应 states.erase(states.begin())
            action = "复用"
        else:
            m, next_id = next_id, next_id + 1   # 对应 pool.create_machine()
            action = "新开"
        insort(states, (job.end, m))            # 对应 states.insert(...)，二分插入保持有序
        machine_of[job.id] = m
        if trace:
            steps.append((job, action, m, list(states)))
    return (machine_of, len(states), steps) if trace else (machine_of, len(states))


# ---------------------------------------------------------------------------
# 模拟 C++ std::set：比较规则决定排序，也决定"哪些元素算重复"
# ---------------------------------------------------------------------------
class OrderedSetSim:
    """元素是 (next_free_time, machine_id)。key 决定比较规则：
    key="time"    —— 只比时间（朋友写的比较器）；
    key="time_id" —— 先比时间，时间相同再比机器编号（正确的比较器）。
    和 C++ 一样：如果已经有一个"等价"的元素（两边谁都不小于谁），insert 什么也不做并返回 False。"""

    def __init__(self, key="time_id"):
        self.key = (lambda s: s[0]) if key == "time" else (lambda s: s)
        self.items = []                          # 按 key 排好序

    def insert(self, state):
        keys = [self.key(s) for s in self.items]
        i = bisect_left(keys, self.key(state))
        if i < len(keys) and keys[i] == self.key(state):
            return False                         # 等价元素已存在：插入失败
        self.items.insert(i, state)
        return True

    def begin(self):
        return self.items[0]                     # 调用方保证非空

    def erase_begin(self):
        self.items.pop(0)

    def __len__(self):
        return len(self.items)


FIX_KEYS = ["comparator", "empty_check", "count", "erase", "tie_break", "sort"]


def reconstructed_model(jobs, fixes):
    """复刻重构出来的面试程序；fixes 是打开的修复集合（FIX_KEYS 的子集）。
    'comparator' 和 'empty_check' 必须打开（否则 C++ 版编译不过或者是未定义行为，没法模拟）。
    返回 (按处理顺序的 [(任务编号, 机器编号)], 打印出来的机器总数)。"""
    assert {"comparator", "empty_check"} <= set(fixes)
    states = OrderedSetSim("time_id" if "tie_break" in fixes else "time")
    next_id = 0
    order = sorted(jobs, key=lambda j: j.start) if "sort" in fixes else list(jobs)
    out = []
    for job in order:
        if len(states) == 0:                     # 朋友的修法：集合为空就先放一台机器进去
            states.insert((job.start, next_id)); next_id += 1
        t, m = states.begin()
        if t > job.start:
            m = next_id; next_id += 1            # 新开一台
        elif "erase" in fixes:
            states.erase_begin()                 # 复用：删掉这台机器的旧状态
        states.insert((job.end, m))
        out.append((job.id, m))
    count = len(states) if "count" in fixes else 0
    return out, count


# ---------------------------------------------------------------------------
# 检查答案
# ---------------------------------------------------------------------------
def validate(jobs, machine_of):
    """同一台机器上的任务两两不重叠（左闭右开：结束 == 开始不算重叠），并且每个任务都分配了。"""
    if set(machine_of) != {j.id for j in jobs}:
        return False
    by_machine = {}
    for j in jobs:
        by_machine.setdefault(machine_of[j.id], []).append((j.start, j.end))
    for iv in by_machine.values():
        iv.sort()
        if any(iv[k][1] > iv[k + 1][0] for k in range(len(iv) - 1)):
            return False
    return True


def max_overlap(jobs):
    """扫描线：同一时刻最多有几个任务在进行。结束事件排在开始事件前面（结束 == 开始可以接上）。"""
    events = sorted([(j.start, 1) for j in jobs] + [(j.end, -1) for j in jobs])
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def brute_force_min(jobs):
    """小规模暴力：试 k = 1, 2, ... 台机器，回溯看能不能排下。用来独立验证"答案 = 最大重叠数"。"""
    jobs = sorted(jobs, key=lambda j: j.start)
    n = len(jobs)
    if n == 0:
        return 0

    def can(k):
        assign = [[] for _ in range(k)]

        def go(i):
            if i == n:
                return True
            tried_empty = False
            for m in range(k):
                if not assign[m]:
                    if tried_empty:
                        continue                 # 空机器都一样，只试一台
                    tried_empty = True
                if all(e <= jobs[i].start or jobs[i].end <= s for s, e in assign[m]):
                    assign[m].append((jobs[i].start, jobs[i].end))
                    if go(i + 1):
                        return True
                    assign[m].pop()
            return False
        return go(0)

    k = 1
    while not can(k):
        k += 1
    return k


def random_jobs(n, seed, horizon=50, max_dur=10, zero_ok=False):
    """随机任务：开始时间在 [0, horizon)，持续时间在 [1, max_dur]（zero_ok 时可以是 0）。
    时间取小整数，故意让"同时结束""首尾相接"经常出现。"""
    rng = random.Random(seed)
    lo = 0 if zero_ok else 1
    return [Job(i, rng.randrange(horizon), rng.randint(lo, max_dur)) for i in range(n)]


# ---------------------------------------------------------------------------
# 演示用：换一种比较规则或处理顺序，看会发生什么
# ---------------------------------------------------------------------------
def trace_with_comparator(jobs, key="time_id"):
    """修好的算法，但集合用 OrderedSetSim(key)。逐步记录：任务、处理前的 begin、决定、机器、insert 是否成功、处理后集合。"""
    states = OrderedSetSim(key)
    next_id, rows = 0, []
    for job in sorted(jobs, key=lambda j: (j.start, j.id)):
        before = states.begin() if len(states) else None
        if len(states) == 0 or states.begin()[0] > job.start:
            m, next_id, action = next_id, next_id + 1, "新开"
        else:
            m, action = states.begin()[1], "复用"
            states.erase_begin()
        ok = states.insert((job.end, m))
        rows.append((job, before, action, m, ok, list(states.items)))
    return rows


def greedy_in_order(jobs, order_key):
    """按 order_key 给任务排序后做同样的贪心（集合按 (空闲时刻, 编号)）。返回 ({任务: 机器}, 机器数)。
    order_key=lambda j: j.start 是正确做法；换成别的顺序用来找反例。"""
    states, machine_of, next_id = [], {}, 0
    for job in sorted(jobs, key=order_key):
        if states and states[0][0] <= job.start:
            _, m = states.pop(0)
        else:
            m, next_id = next_id, next_id + 1
        insort(states, (job.end, m))
        machine_of[job.id] = m
    return machine_of, len(states)
