"""面包店题的图。"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import bakery as B      # noqa: E402
import sim              # noqa: E402

RES = json.loads((Path(__file__).resolve().parent / "data" / "results.json").read_text())
SEG_COL = [ps.BLUE, ps.ORANGE, ps.AQUA, ps.VIOLET]


def fig_heatmap():
    grid = np.array(RES["grid"]); sold = np.array(RES["grid_sold"])
    fs = np.round(np.arange(0.30, 0.7501, 0.05), 2); bs = np.round(np.arange(0.10, 0.6001, 0.05), 2)
    M = np.full((len(bs), len(fs)), np.nan)
    for (f, b, s), v in zip(grid, sold):
        M[np.argmin(abs(bs - b)), np.argmin(abs(fs - f))] = v
    fig, ax = plt.subplots(figsize=(6.6, 4.9), layout="constrained")
    im = ax.imshow(M, origin="lower", cmap=ps.SEQ, extent=(0.275, 0.775, 0.075, 0.625), aspect="auto")
    for (f, b, s), v in zip(grid, sold):
        ax.text(f, b, int(v), ha="center", va="center", fontsize=6.5, color="#0b0b0b" if v > 90 else ps.TEXT)
    for k, c in enumerate(RES["centres"]):
        ax.plot(c["ratio"][0], c["ratio"][1], "x", color=SEG_COL[k], ms=11, mew=2.2, label=f"找到的中心 {k + 1}")
    for t in sim.TYPES:
        ax.plot(t["ratio"][0], t["ratio"][1], "o", mfc="none", mec=ps.TEXT, ms=13, mew=1)
    ax.plot([], [], "o", mfc="none", mec=ps.TEXT, label="模拟器里真实的中心")
    ax.set_xlabel("面粉占比"); ax.set_ylabel("黄油占比（糖 = 1 − 面粉 − 黄油）"); ax.legend(fontsize=7.5, loc="upper right")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("平日卖出数（120 克、1 元）")
    ax.set_title("比例扫描：三块亮区，就是三类顾客", fontsize=9.5)
    return fig


def fig_curves():
    sc = RES["scans"]; segs = RES["world0"]["segs"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    names = ["经典", "重黄油", "甜口"]
    for k, s in enumerate(segs):
        col = SEG_COL[k]
        ms = [(r["key"], r["sold"]) for r in sc if r["phase"] == f"mass{k}"]
        ps_ = [(r["key"], r["sold"]) for r in sc if r["phase"] == f"price{k}"]
        x = np.linspace(45, 125, 200)
        axs[0].plot(*zip(*ms), "o", color=col, ms=5)
        axs[0].plot(x, s["level"] * norm.cdf((x - s["thr"][0]) / s["thr"][1]), color=col, lw=1.3,
                    label=f"{names[k]}：门槛约 {s['thr'][0]:.0f} ± {s['thr'][1]:.0f} 克")
        x = np.linspace(0.8, 6.2, 200)
        axs[1].plot(*zip(*ps_), "o", color=col, ms=5)
        axs[1].plot(x, s["level"] * norm.sf((x - s["wtp"][0]) / s["wtp"][1]), color=col, lw=1.3,
                    label=f"{names[k]}：最高价约 {s['wtp'][0]:.2f} ± {s['wtp'][1]:.2f}")
    axs[0].set_xlabel("质量（克），价格固定 1 元"); axs[0].set_ylabel("平日卖出数"); axs[0].legend(fontsize=7.5)
    axs[0].set_title("质量扫描：低于门槛的人不买", fontsize=9.5)
    axs[1].set_xlabel("价格（元），质量固定 120 克"); axs[1].set_ylabel("平日卖出数"); axs[1].legend(fontsize=7.5)
    axs[1].set_title("价格扫描：贵过最高价的人不买", fontsize=9.5)
    return fig


def fig_profit():
    segs = RES["world0"]["segs"]
    names = ["经典", "重黄油", "甜口"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    ax = axs[0]
    p = np.arange(1.0, 6.5, 0.02)
    for k, s in enumerate(segs):
        seg = dict(ratio=s["ratio"], level=s["level"], thr=s["thr"], wtp=s["wtp"])
        m, pb, lam, prof = B.best_offer(seg, sim.COST_MEAN)
        c = m * float(np.array(s["ratio"]) @ sim.COST_MEAN)
        y = (p - c) * B.predicted_demand(seg, m, p)
        ax.plot(p, y, color=SEG_COL[k], lw=1.5, label=f"{names[k]}（{m:.0f} 克）：最高 {prof:.0f}，价格 {pb:.2f}")
        ax.plot(pb, prof, "o", color=SEG_COL[k])
    ax.set_xlabel("价格"); ax.set_ylabel("平日每天的期望利润"); ax.legend(fontsize=7.5); ax.set_ylim(0, 260)
    ax.set_title("三类顾客各自最赚钱的报价：经典最多", fontsize=9.5)
    ax = axs[1]
    s = segs[RES["world0"]["chosen"]]
    seg = dict(ratio=s["ratio"], level=s["level"], thr=s["thr"], wtp=s["wtp"])
    ms = np.arange(60, 131, 1.0); pr = np.arange(1.5, 4.5, 0.02)
    M, P = np.meshgrid(ms, pr, indexing="ij")
    c = float(np.array(s["ratio"]) @ sim.COST_MEAN)
    Z = (P - M * c) * B.predicted_demand(seg, M, P)
    im = ax.contourf(P, M, Z, levels=np.linspace(0, Z.max(), 12), cmap=ps.SEQ)
    m, pb, _, prof = B.best_offer(seg, sim.COST_MEAN)
    ax.plot(pb, m, "x", color=ps.ORANGE, ms=10, mew=2)
    ax.set_xlabel("价格"); ax.set_ylabel("质量（克）")
    fig.colorbar(im, ax=ax, shrink=0.85).set_label("平日期望利润")
    ax.set_title(f"经典：最好在 {m:.0f} 克、{pb:.2f} 元附近，周围很平", fontsize=9.5)
    return fig


def fig_timeline():
    head = RES["pnl_head"]; ex = RES["exploit_sample"][:42]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    ax = axs[0]
    cum = np.cumsum([h["pnl"] for h in head]) / 1000
    col = {"ratio": ps.ORANGE, "closed": ps.MUTED, "trial": ps.AQUA, "exploit": ps.BLUE}
    lab = {"ratio": "比例扫描", "mass/price": "质量、价格扫描", "closed": "周末关门", "trial": "试做两周", "exploit": "正式经营"}
    seen = set()
    for i, h in enumerate(head):
        ph = "mass/price" if h["phase"].startswith(("mass", "price")) else h["phase"]
        c = col.get(ph, ps.VIOLET)
        ax.plot([i, i + 1], [cum[i - 1] if i else 0, cum[i]], color=c, lw=1.6, label=lab.get(ph) if ph not in seen else None)
        seen.add(ph)
    ax.axhline(0, color=ps.EDGE, lw=0.8)
    ax.set_xlabel("第几天"); ax.set_ylabel("累计盈亏（千元）"); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("前 420 天：先亏约 3 万摸清顾客，第 280 天左右回本", fontsize=9)
    ax = axs[1]
    i = np.arange(len(ex))
    ax.plot(i, [e["sold"] for e in ex], color=ps.BLUE, lw=1.2, marker="o", ms=2.5, label="卖出")
    ax.plot(i, [e["n"] for e in ex], color=ps.ORANGE, lw=1, ls="--", label="烤的数量")
    ax.plot(i, [e["lam"] for e in ex], color=ps.TEXT2, lw=0.8, ls=":", label="预测的平均需求")
    ax.set_xlabel("正式经营的第几天"); ax.set_ylabel("个数"); ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax.set_title("平日约 120、周末约 200；烤的数量比平均多一点", fontsize=9)
    return fig
