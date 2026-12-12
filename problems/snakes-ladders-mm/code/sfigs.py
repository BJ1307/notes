"""蛇梯棋做市题的图。"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import snakes as S      # noqa: E402

RES = json.loads((Path(__file__).resolve().parent / "data" / "results.json").read_text())


def fig_values():
    """10×10：从每一格出发还要掷几次；直线是没有蛇和梯子时的 (100 − s + 5/3)/3.5。"""
    N, J = S.BOARDS["10x10"]
    E = S._E("10x10")
    xs = [s for s in range(1, N) if s not in J]
    fig, ax = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    ax.plot(xs, [E[s] for s in xs], color=ps.BLUE, lw=1.6, marker="o", ms=2.2, label="有梯子 26→79、蛇 84→31（精确）")
    t = np.arange(1, N)
    ax.plot(t, [(N - s + 5 / 3) / 3.5 for s in t], color=ps.TEXT2, lw=1, ls="--", label="没有蛇和梯子：(100 − s + 5/3) / 3.5")
    ax.axvline(26, color=ps.AQUA, lw=0.9, ls=":"); ax.text(26.5, 31, "梯子底 26", color=ps.AQUA, fontsize=8)
    ax.axvline(84, color=ps.ORANGE, lw=0.9, ls=":"); ax.text(84.5, 31, "蛇头 84", color=ps.ORANGE, fontsize=8)
    ax.set_xlabel("现在在第几格 s"); ax.set_ylabel("还要掷几次（期望）"); ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"从第 1 格出发平均掷 {E[1]:.2f} 次；梯子前面几格的期望明显低一截，蛇后面的格子要加上“再被咬”的可能", fontsize=9)
    return fig


def fig_info():
    """10×10：在每一格，掷完一次以后公平价的变化 V' − V 的范围；±0.75 是 1.5 wide 的一半。"""
    N, J = S.BOARDS["10x10"]
    E = S._E("10x10")
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained", gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axs[0]
    for s in range(1, N):
        if s in J:
            continue
        ch = S.jumps_after(N, J, s, E)
        bad = max(abs(c) for c in ch) > 0.75 + 1e-9
        ax.plot([s, s], [min(ch), max(ch)], color=ps.ORANGE if bad else ps.BLUE, lw=1.6)
    ax.axhspan(-0.75, 0.75, color=ps.FILL_SOFT, zorder=0)
    ax.axhline(0.75, color=ps.TEXT2, lw=0.7, ls="--"); ax.axhline(-0.75, color=ps.TEXT2, lw=0.7, ls="--")
    ax.set_ylim(-18, 18); ax.set_xlabel("现在在第几格"); ax.set_ylabel("掷一次以后公平价变多少")
    ax.set_title("蓝：变化不超过 ±0.75，1.5 wide 盖得住；橙：超过（大的那些是下一次可能落到梯子底或蛇头）", fontsize=8.6)
    ax = axs[1]
    s = 40
    ch = S.jumps_after(N, J, s, E)
    ax.bar(range(1, 7), ch, color=ps.FILL, edgecolor=ps.BLUE)
    for k, c in enumerate(ch, 1):
        ax.text(k, c + (0.04 if c > 0 else -0.1), f"{c:+.2f}", ha="center", fontsize=8, color=ps.TEXT)
    ax.axhline(0.75, color=ps.TEXT2, lw=0.7, ls="--"); ax.axhline(-0.75, color=ps.TEXT2, lw=0.7, ls="--")
    ax.set_ylim(-0.95, 0.95); ax.set_xticks(range(1, 7)); ax.set_xlabel("掷出的点数")
    ax.set_title(f"第 {s} 格：1 − 点数/3.5", fontsize=9)
    return fig


def fig_frontier():
    """不同报法的期望和标准差（10×10 和 8×8 有蛇）。"""
    lab = {"A": "只和 A 做", "AB_f1": "A + B 平仓（只在掷出 1 时）", "AB_f2": "A + B 平仓（掷出 1–2）",
           "AB_f3": "A + B 平仓（掷出 1–3）", "ABskip_f1": "同上 + 跳之前不给 A 报（1）",
           "ABskip_f2": "同上 + 跳之前不给 A 报（1–2）", "ABskip_f3": "同上 + 跳之前不给 A 报（1–3）"}
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    for ax, name in zip(axs, ("10x10", "8x8 蛇 60→21")):
        d = RES[name]
        short = {"A": "只和 A 做", "AB_f1": "1", "AB_f2": "1–2", "AB_f3": "1–3", "ABskip_f1": "1", "ABskip_f2": "1–2", "ABskip_f3": "1–3"}
        for k, col, mk, off in (("A", ps.TEXT2, "s", (-10, 8)), ("AB_f1", ps.BLUE, "o", (-6, 8)), ("AB_f2", ps.BLUE, "o", (-6, 8)),
                                ("AB_f3", ps.BLUE, "o", (-6, 8)), ("ABskip_f1", ps.ORANGE, "^", (6, -12)),
                                ("ABskip_f2", ps.ORANGE, "^", (6, -12)), ("ABskip_f3", ps.ORANGE, "^", (6, -12))):
            ax.plot(d[k]["sd"], d[k]["mean"], mk, color=col, ms=7)
            ax.annotate(short[k], (d[k]["sd"], d[k]["mean"]), textcoords="offset points", xytext=off, fontsize=7.5, color=col)
        ax.set_xlabel("一局盈亏的标准差"); ax.set_ylabel("一局盈亏的期望")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlim(0, max(d[k]["sd"] for k in lab) * 1.15)
        ax.set_ylim(0, max(d[k]["mean"] for k in lab) * 1.2)
    return fig
