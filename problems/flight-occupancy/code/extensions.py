"""拓展：等车时间悖论；按成交量加权的成交大小；从乘客的回答反推航班平均。"""
import numpy as np


def bus_paradox(mean_gap=10.0, n_buses=200000, n_riders=200000, seed=0):
    """公交车按泊松过程到站（间隔指数分布，均值 mean_gap）。乘客在随机时刻到站：
    返回 (平均间隔, 乘客碰上的间隔的平均, 乘客的平均等待)。"""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(mean_gap, n_buses)
    t = np.cumsum(gaps)
    arrive = rng.uniform(0, t[-1], n_riders)
    nxt = np.searchsorted(t, arrive)                 # 下一班车的编号
    prev = np.where(nxt > 0, t[nxt - 1], 0.0)
    return gaps.mean(), (t[nxt] - prev).mean(), (t[nxt] - arrive).mean()


def lognormal_size_biased(mu=0.0, sigma=1.0, n=1_000_000, seed=0):
    """成交大小对数正态。返回 (按笔数的平均, 按成交量加权的平均, 公式 E·e^{σ²})。"""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(mu, sigma, n)
    return x.mean(), (x * x).sum() / x.sum(), np.exp(mu + sigma ** 2 / 2) * np.exp(sigma ** 2)


def recover_flight_mean(experienced):
    """乘客看到的上座率按 1/x 加权，去掉按大小加权：航班平均 = 1 / E*[1/X]（调和平均）。"""
    return 1.0 / np.mean(1.0 / np.asarray(experienced))
