"""筹码投资组合这一页的图。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import portfolio as P   # noqa: E402


def _w(names, n, W0):
    prob, pay, price = P.table(names)
    return prob, P.wealth(n, W0, pay, price)


def fig_q1():
    names = P.QUESTIONS[1]
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    ax = axs[0]
    for n, lab, c in (([0, 12, -16, 7], "对数最优：d4 买 12、d6 卖 16、无风险 7", ps.BLUE),
                      ([0, 0, -51, 15], "期望最大：d6 卖 51、无风险 15", ps.ORANGE)):
        prob, w = _w(names, n, 100)
        ax.plot(np.arange(1, 49), np.sort(w), "o-", ms=3, lw=1.3, color=c, label=lab)
    ax.axhline(100, color=ps.MUTED, lw=0.8, ls="--")
    ax.set_xlabel("48 种结果，按结算后财富从小到大排"); ax.set_ylabel("结算后财富（筹码）")
    ax.legend(fontsize=7.6, loc="upper left")
    ax = axs[1]
    x, _ = P.continuous(names, 100)
    prob, pay, price = P.table(names)
    risky = [0, 1, 2]
    fs = np.linspace(0, 3.0, 61)
    ce, ev = [], []
    for f in fs:
        n = np.zeros(4); n[risky] = f * x[risky]
        n[3] = (100 - price[risky] @ n[risky]) / 19
        w = P.wealth(n, 100, pay, price)
        ce.append(np.exp(prob @ np.log(w)) if w.min() > 0 else np.nan); ev.append(prob @ w)
    ax.plot(fs, ce, color=ps.BLUE, label="确定性等价 exp(E ln W)")
    ax.plot(fs, ev, color=ps.ORANGE, ls="--", label="期望财富 E[W]")
    ax.axvline(1, color=ps.MUTED, lw=0.8); ax.axhline(100 * 20 / 19, color=ps.AQUA, lw=0.8, ls=":")
    ax.text(1.03, 101, "全 Kelly", fontsize=7.6, color=ps.TEXT2); ax.text(2.2, 106, "全买无风险 105.3", fontsize=7.4, color=ps.AQUA)
    ax.set_xlabel("把 Kelly 仓位放大几倍"); ax.set_ylabel("筹码"); ax.legend(fontsize=7.6, loc="upper left")
    return fig


def fig_q2():
    names = P.QUESTIONS[2]
    M = np.arange(1, 5)
    pm = np.array([10, 22, 22, 10]) / 64
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.4), layout="constrained")
    ax = axs[0]
    ax.bar(M, pm, color=ps.FILL)
    for m, p in zip(M, pm):
        ax.text(m, p + 0.01, f"{int(p * 64)}/64", ha="center", fontsize=8, color=ps.TEXT)
    ax.set_xticks(M); ax.set_xlabel("三个 d4 的中位数 M"); ax.set_ylabel("概率"); ax.set_ylim(0, 0.42)
    ax = axs[1]
    for k, (n, lab, c) in enumerate((([25, 0, 3], "不买保险：M 25 份、无风险 3", ps.ORANGE),
                                     ([46, 11, 0], "买保险：M 46 份、保险 11 份", ps.BLUE))):
        prob, w = _w(names, n, 113)
        ax.bar(M + (k - 0.5) * 0.38, w, width=0.36, color=c, label=lab)
    ax.axhline(113, color=ps.MUTED, lw=0.8, ls="--")
    ax.set_xticks(M); ax.set_xlabel("M"); ax.set_ylabel("结算后财富"); ax.legend(fontsize=7.6, loc="upper left")
    return fig


def fig_q3():
    X = np.arange(1, 7)
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.4), layout="constrained")
    ax = axs[0]
    ax.plot(X, X ** 2, "o", color=ps.BLUE, ms=7, label="X² 的支付")
    xx = np.linspace(0.6, 6.4, 50)
    ax.plot(xx, 7 * xx - 28 / 3, color=ps.ORANGE, lw=1.4, label="回归直线 7X − 28/3")
    for x in X:
        ax.plot([x, x], [x * x, 7 * x - 28 / 3], color=ps.MUTED, lw=0.8)
    ax.set_xlabel("X"); ax.set_ylabel("支付"); ax.legend(fontsize=7.8)
    ax = axs[1]
    pnl = 7 * X - X ** 2 - (7 * 3.2 - 15.5)
    ax.bar(X, pnl, color=[ps.AQUA if v > 0 else ps.ORANGE for v in pnl])
    for x, v in zip(X, pnl):
        ax.text(x, v + (0.15 if v > 0 else -0.45), f"{v:+.1f}", ha="center", fontsize=8, color=ps.TEXT)
    ax.axhline(0, color=ps.EDGE, lw=0.8)
    ax.set_xlabel("X"); ax.set_ylabel("盈亏（筹码）")
    ax.set_title("买 7 份 X、卖 1 份 X²：成本 6.9，平均赚 2.43", fontsize=9, color=ps.TEXT)
    return fig


def fig_q4(res):
    names = ["coin", "d4", "d6", "M", "ins", "X", "X2", "rf"]
    lab = ["硬币", "d4", "d6", "中位数 M", "保险", "X", "X²", "无风险"]
    fig, ax = plt.subplots(figsize=(9.4, 3.4), layout="constrained")
    x = np.arange(len(names))
    for k, (key, title, c) in enumerate((("noborrow", "不能借钱", ps.BLUE), ("borrow", "可以卖出无风险（借钱）", ps.ORANGE))):
        r = res[key]
        capital = [r["n"][r["names"].index(nm)] * P.PRODUCTS[nm][0] for nm in names]
        ax.bar(x + (k - 0.5) * 0.38, capital, width=0.36, color=c, label=title)
    ax.axhline(0, color=ps.EDGE, lw=0.8)
    ax.set_xticks(x, lab); ax.set_ylabel("占用资金 = 份数 × 价格（负数是卖出收到的钱）")
    ax.legend(fontsize=8)
    return fig
