"""3×3 格子做市题的图（纸笔版）。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import grid as G        # noqa: E402

POL = [("paper", "纸笔规则", ps.BLUE), ("lookahead", "只看下一张能否放下", ps.AQUA),
       ("band", "笔记里的 5 条斜带", ps.ORANGE), ("diagfirst", "先占对角线", ps.MUTED)]
GOOD, BAD = "#2e7d4f", "#7a2e2e"


def board(ax, g, title=None, hl=None, sub=None, shade=None, fs=13):
    """画 3×3 格子。g：9 个数（0 = 空）；hl：橙框；sub：每格下方的小字；shade：{格子: 颜色}。"""
    ax.set_xlim(0, 3); ax.set_ylim(3, 0); ax.set_aspect("equal"); ax.axis("off")
    for i in range(9):
        r, c = divmod(i, 3)
        fc = (shade or {}).get(i, ps.NODE if g[i] else ps.BG)
        ax.add_patch(Rectangle((c, r), 1, 1, fc=fc, ec=ps.EDGE, lw=1))
        if g[i]:
            ax.text(c + 0.5, r + 0.47, str(g[i]), ha="center", va="center", fontsize=fs, color=ps.TEXT)
        if sub is not None and sub[i]:
            ax.text(c + 0.5, r + 0.82, sub[i], ha="center", va="center", fontsize=7.2, color=ps.TEXT2)
    if hl is not None:
        r, c = divmod(hl, 3)
        ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fc="none", ec=ps.ORANGE, lw=2.2))
    if title:
        ax.set_title(title, fontsize=8.6, color=ps.TEXT, pad=4)


def fig_rules():
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 4.1), layout="constrained")
    g = (5, 0, 0, 0, 0, 0, 0, 0, 0)
    ok = G.legal_cells(g, 3)
    board(axs[0], g, "左上是 5，来了一张 3：绿色的格子能放", shade={i: (GOOD if i in ok else BAD) for i in range(9) if not g[i]},
          sub=["", "要 > 5", "要 > 5", "要 > 5", "", "", "要 > 5", "", ""])
    g = (5, 0, 0, 0, 3, 0, 0, 0, 0)
    sub = ["", "> 5 且 < 3", "", "> 5 且 < 3", "", "", "", "", ""]
    board(axs[1], g, "左上 5、中心 3（不同行不同列，允许）\n上中和左中永远放不进东西：死格", shade={1: BAD, 3: BAD}, sub=sub)
    g = (2, 0, 5, 0, 5, 0, 0, 0, 0)
    w = G.window(g, 1)
    board(axs[2], g, "左上 2、右上 5、中心 5\n上中被夹住：只能放 3 或 4", shade={1: GOOD}, sub=["", f"窗口 {w[0]}–{w[1]}", "", "", "", "", "", "", ""])
    return fig


def fig_fullgrid():
    g = (1, 3, 5, 3, 5, 8, 5, 8, 10)
    fig, ax = plt.subplots(figsize=(5.6, 4.2), layout="constrained")
    board(ax, g, fs=15)
    ax.set_xlim(-0.2, 4.1); ax.set_ylim(4.0, -0.5)
    for r in range(3):
        ax.text(3.15, r + 0.5, f"行 {sum(g[r * 3:(r + 1) * 3])}", va="center", fontsize=9, color=ps.AQUA)
    for c in range(3):
        ax.text(c + 0.5, 3.3, f"列 {sum(g[c::3])}", ha="center", fontsize=9, color=ps.AQUA)
    ax.text(3.15, 3.3, f"主对角 {g[0] + g[4] + g[8]}", fontsize=9, color=ps.ORANGE)
    ax.text(3.15, -0.25, f"反对角 {g[2] + g[4] + g[6]}", fontsize=9, color=ps.ORANGE)
    ax.text(1.5, 3.75, f"合计 {G.score(g)}", ha="center", fontsize=10, color=ps.TEXT)
    return fig


def fig_windows(g):
    fig, ax = plt.subplots(figsize=(4.4, 3.6), layout="constrained")
    sub = []
    for i in range(9):
        w = None if g[i] else G.window(g, i)
        sub.append("" if g[i] else ("死格" if w is None else f"能放 {w[0]}–{w[1]}"))
    board(ax, g, sub=sub, shade={i: GOOD for i in range(9) if not g[i] and G.window(g, i)})
    return fig


def fig_walk(steps, last_card=None):
    n = len(steps) + (1 if last_card else 0)
    fig, axs = plt.subplots(1, n, figsize=(1.22 * n + 0.6, 2.25), layout="constrained")
    for k, (ax, (g, v, i)) in enumerate(zip(axs, steps)):
        board(ax, G.place(g, i, v), f"第 {k + 1} 张：{v}", hl=i, fs=10)
    if last_card:
        g, v = last_card
        board(axs[-1], g, f"第 {n} 张：{v} 放不下", fs=10, shade={i: BAD for i in range(9) if not g[i]})
    return fig


def fig_check(hand, exact):
    """hand / exact：dict，键 s（每一阶段下一张放得下的概率）、end（结束时放了 k 张的概率）、lines（放了 k 张时填满几条线）。"""
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3), layout="constrained")
    k = np.arange(3, 9)
    axs[0].plot(k, [hand["s"][x] for x in k], "o-", color=ps.ORANGE, label="手算")
    axs[0].plot(k, [exact["s"][x] for x in k], "s--", color=ps.BLUE, label="精确（纸笔规则）")
    axs[0].set_xlabel("已经放了几张"); axs[0].set_ylabel("下一张放得下的概率"); axs[0].legend(fontsize=7.6)
    k = np.arange(3, 10)
    axs[1].bar(k - 0.18, [hand["end"][x] for x in k], width=0.36, color=ps.ORANGE, label="手算")
    axs[1].bar(k + 0.18, [exact["end"][x] for x in k], width=0.36, color=ps.BLUE, label="精确")
    axs[1].set_xlabel("结束时放了几张"); axs[1].set_ylabel("概率"); axs[1].legend(fontsize=7.6)
    axs[2].plot(k, [hand["lines"][x] for x in k], "o-", color=ps.ORANGE, label="手算")
    axs[2].plot(k, [exact["lines"][x] for x in k], "s--", color=ps.BLUE, label="精确")
    axs[2].set_xlabel("结束时放了几张"); axs[2].set_ylabel("填满了几条线"); axs[2].legend(fontsize=7.6)
    return fig


def fig_dist(res):
    fig, ax = plt.subplots(figsize=(9.6, 3.5), layout="constrained")
    bins = np.arange(0, 200, 5)
    for key, lab, col in POL:
        h = res[key]["hist"]
        sc = np.array([int(k) for k in h]); p = np.array(list(h.values()))
        ax.step(bins[:-1], np.histogram(sc, bins=bins, weights=p)[0], where="post", color=col, lw=1.6,
                label=f"{lab}：平均 {res[key]['ev']:.1f}")
    ax.set_xlabel("一局的分数"); ax.set_ylabel("概率（每 5 分一格）"); ax.set_xlim(0, 195); ax.legend(fontsize=7.8)
    return fig


def fig_mm(res):
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), layout="constrained")
    ax = axs[0]
    c = np.linspace(10, 70, 300)
    for key, lab, col in POL:
        mu = res[key]["ev"]
        ax.plot(c, [G.market_pnl(x, 20, mu) for x in c], color=col, label=f"真实期望 {mu:.0f}（{lab}）")
    ax.axhline(0, color=ps.MUTED, lw=0.8)
    ax.axvline(39.6, color=ps.TEXT2, lw=0.8, ls=":"); ax.text(40.3, 11, "第 1 局的中心 39.6", fontsize=7.4, color=ps.TEXT2)
    ax.set_ylim(-22, 13); ax.set_xlabel("报价中心（20 wide：中心 ± 10）"); ax.set_ylabel("你一笔的期望盈亏")
    ax.legend(fontsize=7, loc="lower center")
    ax = axs[1]
    widths = np.arange(20, 0, -2)
    for a, col in ((4, ps.BLUE), (10, ps.AQUA), (16, ps.ORANGE)):
        mus = np.linspace(-a, a, 401)
        each = G.ladder_pnl(widths, 0, mus, np.full(len(mus), 1 / len(mus)))
        ax.plot(np.arange(1, len(widths) + 1), np.cumsum(each), "o-", color=col, ms=3.5, label=f"真实值在中心 ±{a} 之间")
    ax.axhline(0, color=ps.MUTED, lw=0.8)
    ax.set_xticks(range(1, 11), [f"{w}" for w in widths], fontsize=7.6)
    ax.set_xlabel("报到第几个 market（宽度）"); ax.set_ylabel("累计期望盈亏"); ax.legend(fontsize=7.4)
    return fig
