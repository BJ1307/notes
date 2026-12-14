"""100 人换队：每个人只关心自己最后排第几（越小越好），大家同时决定，看到别人怎么做后谁也不想改（均衡）。
都用“阈值策略”：原来排在前 s 位的人不动，s+1 到 n 位的人换（或尝试换）。无差异时选择不动。
期望用分数精确计算。"""
import random
from fractions import Fraction as F


def equilibrium(n, switch_value, stay_value):
    """找阈值 s：
    第 s+1 位（最前面的换队者）严格愿意换：switch_value(s) < stay_value(s, s+1)；
    第 s 位（最后一个不动的人）不愿意换：如果他也换，switch_value(s-1) ≥ stay_value(s-1, s)。"""
    out = []
    for s in range(0, n):
        ok_front = switch_value(s) < stay_value(s, s + 1)
        ok_last = s == 0 or switch_value(s - 1) >= stay_value(s - 1, s)
        if ok_front and ok_last:
            out.append(s)
    return out


def main_problem(n=100):
    """主问题：后面 k = n − s 个人换到第二队，随机排列，期望位置 (k+1)/2；不动的人位置不变。"""
    return equilibrium(n, lambda s: F(n - s + 1, 2), lambda s, i: F(i))


def switch_back(s, k):
    """追问 1：第一队剩 s 人，第二队 k 人（顺序已知）。第二队最后 m 个人换回第一队，随机排在第一队后面。
    最前面的换回者在第二队第 k−m+1 位，换回后期望位置 s + (m+1)/2。"""
    for m in range(0, k + 1):
        front = m == 0 or F(s) + F(m + 1, 2) < k - m + 1
        last = m == k or F(s) + F(m + 2, 2) >= k - m
        if front and last:
            return m
    return None


def half_success(n=100, fail="keep"):
    """追问 2：每个人尝试换队成功的概率 1/2。A 个人尝试时，成功者在第二队随机排列：
    一个尝试者成功后的期望位置 = 1 + (A−1)/4（别的 A−1 人里平均一半成功，其中一半排在他前面）。
    fail="keep"：失败的人留在原位；fail="back"：失败的人排到第一队最后（失败者之间随机）。"""
    def value(s, i):                                    # 第 i 位（i = s+1 是最前面的尝试者）尝试换队的期望
        A = n - s                                       # 尝试的人数（包括他）
        succ = 1 + F(A - 1, 4)
        if fail == "keep":
            failv = F(i)                                # 失败 = 留在原位（前面没有尝试者失败留下，他就是第 s+1 位）
        else:
            failv = s + 1 + F(A - 1, 4)                 # 排到 s 个不动的人后面，失败者之间随机
        return F(1, 2) * succ + F(1, 2) * failv
    # 不尝试：他排在 s 个不动的人后面（keep：前面的尝试者失败会留在他前面，但他是最前面的尝试者，前面没有）
    return equilibrium(n, lambda s: value(s, s + 1), lambda s, i: F(i))


def unlimited_value(s, n=100):
    """追问 3：前 s 人不动，后 n−s 人换到第二队（随机排列），之后两队来回换直到一样长（各 n/2 人）。
    所有人最后的位置加起来固定 = 2 × (1 + … + n/2)；不动的人占 1 + … + s（s ≤ n/2）；
    换队者按对称性平分剩下的。"""
    h = n // 2
    return F(h * (h + 1) - s * (s + 1) // 2, n - s)


def unlimited(n=100):
    return equilibrium(n, lambda s: unlimited_value(s, n), lambda s, i: F(i))


def balance(q1, q2, order="back"):
    """两队来回换直到长度差 ≤ 1。order="back"：长队最后一个人换；order="front"：长队里第一个能换得更好的人换。"""
    q1, q2 = list(q1), list(q2)
    while abs(len(q1) - len(q2)) >= 2:
        long_, short = (q1, q2) if len(q1) > len(q2) else (q2, q1)
        if order == "back":
            person = long_.pop()
        else:
            person = long_.pop(len(short) + 1)          # 第 len(short)+2 位换过去能排到 len(short)+1，严格更好
        short.append(person)
    return q1, q2


def simulate_unlimited(s, n=100, trials=20000, order="back", seed=1):
    """模拟追问 3：换队者最后的平均位置。"""
    rng = random.Random(seed)
    tot, cnt = 0, 0
    for _ in range(trials):
        q1 = list(range(1, s + 1))
        q2 = list(range(s + 1, n + 1))
        rng.shuffle(q2)
        a, b = balance(q1, q2, order)
        pos = {p: i + 1 for i, p in enumerate(a)} | {p: i + 1 for i, p in enumerate(b)}
        tot += sum(pos[p] for p in range(s + 1, n + 1))
        cnt += n - s
    return tot / cnt


def simulate_half(s, i, n=100, fail="keep", trials=40000, seed=2):
    """模拟追问 2：前 s 人不动、第 s+1 到 n 位尝试换队，第 i 位（i > s）尝试换队后的平均最终位置。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        ok = {p: rng.random() < 0.5 for p in range(s + 1, n + 1)}
        q2 = [p for p in ok if ok[p]]
        rng.shuffle(q2)
        if fail == "keep":
            q1 = [p for p in range(1, n + 1) if p <= s or not ok[p]]
        else:
            fails = [p for p in ok if not ok[p]]
            rng.shuffle(fails)
            q1 = list(range(1, s + 1)) + fails
        q = q2 if ok[i] else q1
        tot += q.index(i) + 1
    return tot / trials


def faster_queue(n=100, r=2):
    """拓展：第二队的服务速度是第一队的 r 倍。比较的是等待时间（以第一队“一个位置”为单位）：
    第二队的第 p 位相当于第一队的 p / r。换队者平均 (k+1)/(2r)。"""
    return equilibrium(n, lambda s: F(n - s + 1, 2 * r), lambda s, i: F(i))
