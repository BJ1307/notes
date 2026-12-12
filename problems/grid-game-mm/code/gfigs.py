"""3×3 格子做市题的图。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import grid as G        # noqa: E402

POL = [("optimal", "最优（动态规划）", ps.BLUE), ("cover", "覆盖法", ps.AQUA), ("lookahead", "看下一张能否放下", ps.VIOLET),
       ("band", "固定斜带", ps.ORANGE), ("diagfirst", "先占对角线", ps.MUTED)]


def board(ax, g, title=None, hl=None, sub=None, fs=13, bg=True):
    """画一个 3×3 格子：g 是 9 个数（0 = 空）；hl 是要框出来的格子；sub 是每格右下角的小字；bg=False 时不画底色（下面有热图）。"""
    ax.set_xlim(0, 3); ax.set_ylim(3, 0); ax.set_aspect("equal"); ax.axis("off")
    for i in range(9):
        r, c = divmod(i, 3)
        ax.add_patch(Rectangle((c, r), 1, 1, fc=(ps.NODE if g[i] else ps.BG) if bg else "none", ec=ps.EDGE, lw=1))
        if g[i]:
            ax.text(c + 0.5, r + 0.5, str(g[i]), ha="center", va="center", fontsize=fs, color=ps.TEXT)
        if sub is not None and sub[i] is not None:
            ax.text(c + 0.93, r + 0.9, sub[i], ha="right", va="bottom", fontsize=6.6, color=ps.TEXT2)
    if hl is not None:
        r, c = divmod(hl, 3)
        ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fc="none", ec=ps.ORANGE, lw=2.2))
    if title:
        ax.set_title(title, fontsize=8.6, color=ps.TEXT, pad=4)


def fig_dist(res):
    fig, ax = plt.subplots(figsize=(9.6, 3.6), layout="constrained")
    bins = np.arange(0, 200, 5)
    for key, lab, col in POL[:2] + POL[3:]:
        h = res["policies"][key]["hist"]
        sc = np.array([int(k) for k in h]); p = np.array(list(h.values()))
        pm = np.histogram(sc, bins=bins, weights=p)[0]
        ax.step(bins[:-1], pm, where="post", color=col, lw=1.6, label=f"{lab}：平均 {res['policies'][key]['ev']:.1f}")
    ax.set_xlabel("一局的分数"); ax.set_ylabel("概率（每 5 分一格）"); ax.set_xlim(0, 195)
    ax.legend(fontsize=7.8)
    return fig


def fig_first(df):
    fig, axs = plt.subplots(2, 5, figsize=(10.4, 4.6), layout="constrained")
    for v in range(1, 11):
        ax = axs[(v - 1) // 5, (v - 1) % 5]
        vals = df[df.card == v].set_index("cell").value.reindex(range(9)).to_numpy()
        best = int(np.argmax(vals))
        g = [0] * 9
        ax.imshow(vals.reshape(3, 3), cmap="viridis", vmin=5, vmax=62, extent=(0, 3, 3, 0))
        board(ax, g, title=f"第一张是 {v}", hl=best, bg=False)
        for i in range(9):
            r, c = divmod(i, 3)
            ax.text(c + 0.5, r + 0.5, f"{vals[i]:.0f}", ha="center", va="center", fontsize=10,
                    color="black" if vals[i] > 40 else "white")
    return fig


def fig_cells(res):
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.7), layout="constrained", gridspec_kw=dict(width_ratios=[1, 2.3]))
    o = res["policies"]["optimal"]
    m, p = o["cellmean"], o["cellp"]
    ax = axs[0]
    ax.imshow(np.array(m).reshape(3, 3), cmap="viridis", vmin=1, vmax=10, extent=(0, 3, 3, 0))
    board(ax, [0] * 9, title="最优玩法：平均牌面（小字：填上的概率）", bg=False)
    for i in range(9):
        r, c = divmod(i, 3)
        col = "black" if m[i] > 6 else "white"
        ax.text(c + 0.5, r + 0.45, f"{m[i]:.1f}", ha="center", va="center", fontsize=12, color=col)
        ax.text(c + 0.93, r + 0.9, f"{p[i]:.0%}", ha="right", va="bottom", fontsize=7, color=col)
    ax = axs[1]
    x = np.arange(8)
    w = 0.8 / 4
    for k, (key, lab, col) in enumerate([POL[0], POL[1], POL[3], POL[4]]):
        ax.bar(x + (k - 1.5) * w, res["policies"][key]["pline"], width=w, color=col, label=lab)
    ax.set_xticks(x, G.LINE_NAMES, fontsize=8); ax.set_ylabel("这条线被填满的概率"); ax.legend(fontsize=7.4, ncol=2)
    return fig


def fig_example(ex):
    steps = ex["steps"]
    fig, axs = plt.subplots(1, len(steps), figsize=(1.25 * len(steps) + 0.6, 2.2), layout="constrained")
    for k, (ax, s) in enumerate(zip(axs, steps)):
        g = list(s["grid"])
        if s["opt"] is not None:
            g[s["opt"]] = s["card"]
        board(ax, g, title=f"第 {k + 1} 张：{s['card']}", hl=s["opt"], fs=10)
    return fig


def fig_mm(res):
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), layout="constrained")
    ax = axs[0]
    c = np.linspace(15, 75, 300)
    for key, lab, col in [POL[0], POL[1], POL[3], POL[4]]:
        mu = res["policies"][key]["ev"]
        ax.plot(c, [G.market_pnl(x, 20, mu) for x in c], color=col, label=f"真实期望 {mu:.1f}（{lab}）")
    ax.axhline(0, color=ps.MUTED, lw=0.8)
    ax.axvline(39.6, color=ps.TEXT2, lw=0.8, ls=":"); ax.text(40.3, 11, "第 1 局的中心 39.6", fontsize=7.4, color=ps.TEXT2)
    ax.set_ylim(-25, 13); ax.set_xlabel("报价中心（20 wide：中心 ± 10）"); ax.set_ylabel("你一笔的期望盈亏")
    ax.legend(fontsize=7, loc="lower center")
    ax = axs[1]
    widths = np.arange(20, 0, -2)
    for sd, col in ((2, ps.BLUE), (5, ps.AQUA), (8, ps.ORANGE)):
        mus = np.linspace(-4 * sd, 4 * sd, 401); pr = np.exp(-mus ** 2 / (2 * sd ** 2)); pr /= pr.sum()
        each = G.ladder_pnl(widths, 0, mus, pr)
        ax.plot(np.arange(1, len(widths) + 1), np.cumsum(each), "o-", color=col, ms=3.5, label=f"你对真实期望的误差 ±{sd}")
    ax.axhline(0, color=ps.MUTED, lw=0.8)
    ax.set_xticks(range(1, 11), [f"{w}" for w in widths], fontsize=7.6)
    ax.set_xlabel("报到第几个 market（宽度）"); ax.set_ylabel("累计期望盈亏"); ax.legend(fontsize=7.4)
    return fig
