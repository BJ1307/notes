"""骰子做市 + 锁住的筹码题的图。"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import chips as K       # noqa: E402

RES = json.loads((Path(__file__).resolve().parent / "data" / "results.json").read_text())


def fig_privilege():
    """左：对方 2/3 买、1/3 卖、不看价格时，宽度 1 的 market 的期望随 ask 的变化；右：特殊筹码在最后的价值 max(x + 40, 2x)。"""
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    ax = axs[0]
    a = np.linspace(1, 12, 200)
    for q, col in ((0.5, ps.TEXT2), (2 / 3, ps.BLUE), (0.8, ps.ORANGE)):
        ax.plot(a, [K.mm_ev_width(q, v, 1, 3.5) for v in a], color=col, lw=1.5, label=f"对方买的概率 {q:.2f}")
    ax.axvspan(1, 6, color=ps.FILL_SOFT, zorder=0)
    ax.text(1.2, 3.3, "报价在 1 到 6 之间", fontsize=8, color=ps.TEXT2)
    ax.set_xlabel("ask（bid = ask − 1）"); ax.set_ylabel("做市的人每份的期望"); ax.legend(fontsize=8)
    ax.set_title("对方不看价格：往上挪报价，期望一直涨", fontsize=9.5)
    ax = axs[1]
    x = np.linspace(0, 100, 200)
    ax.plot(x, x + 40, color=ps.TEXT2, lw=1, ls="--", label="不加倍：x + 40")
    ax.plot(x, 2 * x, color=ps.TEXT2, lw=1, ls=":", label="加倍：2x")
    ax.plot(x, np.maximum(x + 40, 2 * x), color=ps.ORANGE, lw=2, label="最后选大的：max(x + 40, 2x)")
    ax.axvline(40, color=ps.EDGE, lw=0.8)
    ax.annotate("", xy=(20, 60), xytext=(60, 120), arrowprops=dict(arrowstyle="-", color=ps.AQUA, lw=1.2, ls="--"))
    ax.text(12, 96, "从 40 出发赌一把 ±20：\n平均 (60 + 120) / 2 = 90 > 80", fontsize=8, color=ps.AQUA)
    ax.set_xlabel("最后活动的筹码 x"); ax.set_ylabel("最后的总筹码"); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("特殊筹码 = 一个行权价 40 的看涨期权：拐点在 40", fontsize=9.5)
    return fig


def fig_policy():
    """对数效用下，最后一轮和第一轮在信息 market 上拿多少筹码出来，和“总财富的 20%”比。"""
    st = RES["log_all"]["stake"]
    xs = np.arange(0, 201)
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    ax = axs[0]
    for t, col in (("5", ps.BLUE), ("1", ps.ORANGE)):
        ax.plot(xs, st[t], color=col, lw=1.4, label="第 1 轮（还剩 5 轮）" if t == "5" else "最后一轮")
    ax.plot(xs, np.minimum(0.2 * (xs + 40), xs), color=ps.TEXT2, lw=1, ls="--", label="凯利：总财富 (x + 40) 的 20%")
    ax.plot(xs, 0.2 * xs, color=ps.TEXT2, lw=1, ls=":", label="加倍以后：x 的 20%")
    ax.axvline(40, color=ps.EDGE, lw=0.8)
    ax.set_xlabel("活动的筹码 x"); ax.set_ylabel("在信息 market 上拿出多少"); ax.legend(fontsize=7.5)
    ax.set_title("最后一轮在 40 附近下得比凯利多：拐点让你愿意冒险", fontsize=9)
    ax = axs[1]
    st = RES["log_fair"]["stake"]
    for t, col in (("1", ps.ORANGE), ("2", ps.AQUA)):
        ax.plot(xs, st[t], color=col, lw=1.4, label="最后一轮" if t == "1" else "倒数第二轮")
    ax.axvline(40, color=ps.EDGE, lw=0.8)
    ax.set_xlim(0, 120)
    ax.set_xlabel("活动的筹码 x"); ax.set_ylabel("在公平 market 上拿出多少")
    ax.legend(fontsize=8); ax.set_title("只有公平 market：最后一轮在 30 到 45 之间赌 20；倒数第二轮先把自己挪进去", fontsize=8.6)
    return fig


def fig_outcomes():
    s = RES["sim"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
    edges = np.arange(0, 400, 10)
    for k, lab, col in (("log", "对数效用最优（凯利 + 最后加倍）", ps.BLUE),):
        h = np.array(s[k]["hist"]) / sum(s[k]["hist"])
        ax.bar(edges[:-1] + 5, h, width=9, color=ps.FILL, edgecolor=col, label=f"{lab}：平均 {s[k]['mean']:.0f}，等价确定 {s[k]['ce']:.0f}")
    ax.axvline(80, color=ps.TEXT2, lw=0.9, ls="--"); ax.text(82, 0.33, "什么都不做：80", fontsize=8, color=ps.TEXT2)
    ax.text(250, 0.2, f"风险中性（每轮全押）：\n平均 {s['allin']['mean']:.0f}，但 {100 * s['allin']['p_le40']:.0f}% 的局只剩 40", fontsize=8, color=ps.ORANGE)
    ax.set_xlabel("最后的总筹码"); ax.set_ylabel("比例"); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("五轮信息 market 的结果分布", fontsize=9.5)
    return fig
