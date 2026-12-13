"""两个公交站（第 197 题）。A 站：相邻两车间隔 U(0, 2) 小时。B 站：每天抛硬币决定间隔是 U(0, 1) 还是 U(0, 4)。
你到站时看到两个站各开走一辆车。纸笔结论：B 站这时开走一辆车，在“1 小时”那天的可能性是 4 倍（车多 4 倍），
后验 4/5；之后两站都从头计时：A 平均等 1 小时，B 平均等 4/5 × 1/2 + 1/5 × 2 = 0.8 小时，先去 B。
按“剩余等待的期望”比较：没车时 4/7 小时后换到 A；按“下一分钟来车的概率”比较：在 B 等满 1 小时（那时已经确定是
4 小时的日子）再去 A，期望 0.425 + 0.15√e ≈ 0.672 小时，更好。代码只用来核对。"""
from math import exp, sqrt
import numpy as np

PRIOR_SHORT = 0.8                      # 看到 B 站开走一辆车之后，“间隔 U(0,1)”的后验


def posterior_short(t, pi=PRIOR_SHORT):
    """在 B 站等了 t 小时还没来车，“1 小时日子”的后验。"""
    a = pi * max(1 - t, 0.0)
    b = (1 - pi) * max(1 - t / 4, 0.0)
    return a / (a + b) if a + b > 0 else 0.0


def remaining_B(t, pi=PRIOR_SHORT):
    """B 站已经等了 t 小时没来车，还要等多久的期望。"""
    p = posterior_short(t, pi)
    return (p * max(1 - t, 0.0) + (1 - p) * (4 - t)) / 2


def remaining_A(s):
    """A 站上一辆车开走 s 小时、还没来下一辆，还要等多久的期望：(2 − s)/2。"""
    return (2 - s) / 2


def hazard_B(t, pi=PRIOR_SHORT):
    """B 站的风险率（接下来单位时间里来车的概率）。"""
    p = posterior_short(t, pi)
    return (p / (1 - t) if t < 1 else 0.0) + (1 - p) / (4 - t)


def hazard_A(s):
    return 1 / (2 - s)


def switch_time_expected():
    """“剩余等待期望”相等的时刻：16(1−t)² + (4−t)² = (2−t)(20 − 17t)，解得 t = 4/7。"""
    return 4 / 7


def wait_then_switch_value():
    """在 B 等到 1 小时再去 A 的期望：0.8 × 1/2 + 0.2 × [1/4 × 1/2 + 3/4 × (1 + r)]，r = √e − 1（A 站在第 1 小时的剩余时间）。"""
    r = sqrt(exp(1)) - 1
    return 0.8 * 0.5 + 0.2 * (0.25 * 0.5 + 0.75 * (1 + r))


def simulate(policy, tau=None, M=200000, dt=1 / 600, seed=3):
    """模拟几种策略（你看得见两个站，换站不花时间）。policy："A"、"B"、"tau"（在 B 等到 tau 再去 A）、
    "expected"（每一刻站在剩余等待期望小的那个站）、"hazard"（站在风险率大的那个站）。返回平均等待（小时）。"""
    rng = np.random.default_rng(seed)
    R = np.where(rng.random(M) < PRIOR_SHORT, 1.0, 4.0)
    nextA = rng.uniform(0, 2, M); nextB = rng.uniform(0, 1, M) * R
    lastA = np.zeros(M); lastB = np.zeros(M); pi = np.full(M, PRIOR_SHORT)
    done = np.zeros(M, bool); wait = np.zeros(M)

    def vpost(t, p0):                                # posterior_short 的数组版本
        a = p0 * np.clip(1 - t, 0, None); b = (1 - p0) * np.clip(1 - t / 4, 0, None)
        return np.where(a + b > 0, a / np.maximum(a + b, 1e-300), 0.0)

    def vrem(t, p0):
        p = vpost(t, p0)
        return (p * np.clip(1 - t, 0, None) + (1 - p) * (4 - t)) / 2

    def vhaz(t, p0):
        p = vpost(t, p0)
        return np.where(t < 1, p / np.maximum(1 - t, 1e-9), 0.0) + (1 - p) / (4 - t)

    for step in range(int(8 / dt)):
        t = step * dt
        if policy == "A":
            atA = np.ones(M, bool)
        elif policy == "B":
            atA = np.zeros(M, bool)
        elif policy == "tau":
            atA = np.full(M, t >= tau)
        elif policy == "expected":
            atA = remaining_A(t - lastA) < vrem(t - lastB, pi)
        else:
            atA = hazard_A(np.minimum(t - lastA, 1.999)) > vhaz(np.minimum(t - lastB, 3.999), pi)
        evA = (~done) & (nextA <= t + dt); evB = (~done) & (nextB <= t + dt)
        bA = evA & atA; bB = evB & ~atA; nb = bA | bB
        wait[nb] = np.where(bA[nb], nextA[nb], nextB[nb]); done |= nb
        mA = evA & ~done
        lastA[mA] = nextA[mA]; nextA[mA] += rng.uniform(0, 2, mA.sum())
        mB = evB & ~done
        g = nextB[mB] - lastB[mB]
        odds = pi[mB] / np.maximum(1 - pi[mB], 1e-300)
        pi[mB] = np.where(g < 1, 4 * odds / (1 + 4 * odds), 0.0)
        lastB[mB] = nextB[mB]; nextB[mB] += rng.uniform(0, 1, mB.sum()) * R[mB]
        if done.all():
            break
    return float(wait.mean())
