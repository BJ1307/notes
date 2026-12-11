"""Optiver TPU 讲义的全部图。每个函数画一张图，数据都来自 derived/ 里从真实模拟器导出的小表。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import plotstyle as ps  # noqa: E402

D = HERE / "derived"
SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
SCOL = {"GPUNV": ps.BLUE, "LIBAI": ps.ORANGE, "SPCE": ps.AQUA, "ZAI": ps.VIOLET}
FIELDS = ["seq", "len", "type", "bid_price", "bid_qty", "ask_price", "ask_qty", "symbol"]
SPREAD = {"GPUNV": 5.0, "LIBAI": 12.0, "SPCE": 2.0, "ZAI": 1.5}


def quotes():
    return pd.read_csv(D / "quotes_theo.csv.gz")


# ----------------------------------------------------------------------------------------------
# 小工具：在时间轴上画一格
def _cell(ax, x, y, text, fc, tc=None, w=0.94, h=0.62, fs=7.6, ec=None, ls="-"):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor=ec or fc, lw=1.0, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc or ps.on(fc))


def _axis(ax, x0, x1, y, label_every=1, base="c0"):
    for c in range(x0, x1 + 1):
        if (c - x0) % label_every == 0:
            lab = base if c == 0 else f"{base}{c:+d}"
            ax.text(c, y, lab, ha="center", va="center", fontsize=7.2, color=ps.TEXT2)


# ----------------------------------------------------------------------------------------------
def fig_one_quote():
    """一条报价的 8 个字段一个时钟一个地到；程序每个时钟跑一次；登记的输出下一个时钟才上线。"""
    fig, ax = plt.subplots(figsize=(9.6, 3.0), layout="constrained")
    ax.set_xlim(-1.9, 9.6); ax.set_ylim(-2.0, 2.2); ax.axis("off")
    vals = ["3", "8", "quote", "422", "20", "427", "81", "GPUNV"]
    for i, (f, v) in enumerate(zip(FIELDS, vals)):
        _cell(ax, i, 1.2, f"{f}\n{v}", ps.FILL, fs=7.4, h=0.8)
    ax.text(-1.85, 1.2, "输入线", va="center", fontsize=9, color=ps.TEXT)
    for i in range(8):
        ax.text(i, 0.45, "跑一次\n程序", ha="center", va="center", fontsize=6.8, color=ps.TEXT2)
    ax.text(-1.85, 0.45, "TPU", va="center", fontsize=9, color=ps.TEXT)
    _cell(ax, 8, -0.4, "6", ps.ORANGE, fs=8)
    ax.text(-1.85, -0.4, "输出线", va="center", fontsize=9, color=ps.TEXT)
    ax.add_patch(FancyArrowPatch((7, 0.15), (7.9, -0.25), arrowstyle="-|>", mutation_scale=10, color=ps.TEXT2, lw=1))
    ax.text(5.6, -0.95, "在 c0+7 看到 symbol 后登记 data(6)，它要到下一个时钟 c0+8 才出现在输出线上", fontsize=7.6,
            color=ps.TEXT2, ha="center", va="top")
    _axis(ax, 0, 9, 2.0)
    for c in range(0, 10):
        ax.plot([c - 0.5, c - 0.5], [-0.75, 1.75], color=ps.GRID, lw=0.6, zorder=0)
    return fig


def fig_order_timings():
    """四种发单方式的时间表：等整条报价（k=13）、看到 bid 再连发（k=9）、提前猜头字段（k=7）、预挂槽位（价格 c0+4，生效 k=7）。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.6), layout="constrained")
    ax.set_xlim(-7.6, 14.6); ax.set_ylim(-4.9, 1.9); ax.axis("off")
    for i, f in enumerate(FIELDS):
        _cell(ax, i, 1.0, f.replace("_", "\n"), ps.FILL, fs=6.6, h=0.75)
    ax.text(-7.5, 1.0, "报价（输入）", va="center", fontsize=8.6, color=ps.TEXT)
    _axis(ax, 0, 14, 1.7, label_every=1)
    rows = [
        ("示例 take.tpu：\n等 symbol 到齐再发", {8: "6", 9: "order", 10: "sym", 11: "side", 12: "qty", 13: "price"}, 13, None),
        ("看到 bid 后\n从头连发", {4: "6", 5: "order", 6: "sym", 7: "side", 8: "qty", 9: "price"}, 9, None),
        ("空线时在 len 处\n先猜发 6, order", {2: "6", 3: "order", 4: "sym", 5: "side", 6: "qty", 7: "price"}, 7, None),
        ("预挂槽位：前 5 个\n字段早就发好", {-4: "6", -3: "order", -2: "sym", -1: "side", 0: "qty", 4: "price"}, 7, (1, 3)),
    ]
    for r, (lab, cells, k, gap) in enumerate(rows):
        y = -0.25 - 1.15 * r
        ax.text(-7.5, y, lab, va="center", fontsize=7.6, color=ps.TEXT)
        for c, v in cells.items():
            fc = ps.ORANGE if v == "price" else ps.BLUE
            _cell(ax, c, y, v, fc, fs=7)
        if gap:
            for c in range(gap[0], gap[1] + 1):
                _cell(ax, c, y, "空闲", ps.BG, tc=ps.TEXT2, ec=ps.MUTED, ls="--", fs=6.6)
        last = max(cells)
        ax.text(14.45, y, f"k = {k}", va="center", ha="right", fontsize=9, color=ps.AQUA if k <= 7 else ps.TEXT)
        if gap:
            ax.text(10.9, y, "价格 c0+4 上线\n订单里有空闲 → +3", va="center", fontsize=6.8, color=ps.TEXT2)
    ax.text(3.5, -4.75, "k = 订单生效时刻 − c0（c0 是 seq 字段到达的时钟）。k 越小越可能抢到；"
                        "k ≤ 6 必赢，k = 7 约 88%，k = 9 约 72%，k = 13 几乎全输。",
            ha="center", fontsize=7.6, color=ps.TEXT2)
    return fig


def fig_win_curve():
    d = pd.read_csv(D / "o1_latency_curve.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained")
    ax = axs[0]
    ax.plot(d.k, d.rate, "o-", color=ps.BLUE, ms=5)
    for k, r in zip(d.k, d.rate):
        if k >= 6:
            ax.annotate(f"{r:.2f}", (k, r), xytext=(4, 6), textcoords="offset points", fontsize=7.5, color=ps.TEXT)
    ax.axvspan(-2.5, 6.5, color=ps.AQUA, alpha=0.08, lw=0)
    ax.text(2, 0.55, "k ≤ 6：100% 成交\n（k = −1 也成交）", ha="center", fontsize=8, color=ps.AQUA)
    ax.text(-1.6, 0.08, "k = −2：\n报价还没生效", fontsize=7, color=ps.TEXT2)
    ax.set_xlabel("订单完成时刻 k（相对 seq 到达）"); ax.set_ylabel("2,371 场比赛里的胜率")
    ax.set_xticks(range(-2, 12)); ax.set_ylim(-0.03, 1.08)
    ax = axs[1]
    ax.bar(d.k, d.net / 1000, color=[ps.AQUA if n > 0 else ps.ORANGE for n in d.net], width=0.7)
    ax.axhline(0, color=ps.EDGE, lw=0.8)
    ax.set_xlabel("订单完成时刻 k"); ax.set_ylabel("全知订单的净利（千美元）")
    ax.set_xticks(range(-2, 12))
    ax.text(8.6, 330, "同样的信息，\n只是晚到几拍", fontsize=8, color=ps.TEXT2, ha="center")
    return fig


def fig_price_ranges():
    t = pd.read_csv(D / "theo_every50.csv.gz")
    q = quotes()
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for s in SYM:
        ax.plot(t.clock / 1000, t[s], color=SCOL[s], lw=1.2, label=s)
    ax.set_yscale("log"); ax.set_xlabel("时钟（千）"); ax.set_ylabel("theo（对数刻度）")
    ax.legend(ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax = axs[1]
    for i, s in enumerate(SYM):
        d = q[q.sym == s]
        ax.add_patch(Rectangle((d.bid.min(), i - 0.3), d.ask.max() - d.bid.min(), 0.6, color=SCOL[s], alpha=0.85))
        ax.text(d.ask.max() * 1.08, i, f"{s}  bid ∈ [{d.bid.min()}, {d.ask.max()}]", va="center", fontsize=7.6, color=ps.TEXT)
    ax.set_xscale("log"); ax.set_xlim(10, 9000); ax.set_ylim(-0.7, 3.7); ax.set_yticks([])
    ax.set_xlabel("一整天里出现过的报价价格（对数）")
    ax.set_title("四段价格区间互不重叠 → 看到 bid 就知道品种", fontsize=9, color=ps.TEXT)
    return fig


def fig_noise():
    q = quotes()
    q["mis"] = (q.bid + q.ask) / 2 - q.th7
    fig, axs = plt.subplots(1, 4, figsize=(10.2, 2.9), layout="constrained", sharey=True)
    for ax, s in zip(axs, SYM):
        d = q[q.sym == s].mis
        sd = d.std()
        z = d / sd
        ax.hist(z, bins=np.linspace(-4, 4, 41), color=SCOL[s], alpha=0.85)
        ax.axvline(0, color=ps.EDGE, lw=0.8)
        ax.axvline(z.mean(), color=ps.TEXT, lw=1.2, ls="--")
        ax.set_title(f"{s}：σ = {sd:.2f}，均值 {z.mean():+.2f}σ", fontsize=8.4, color=ps.TEXT)
        ax.set_xlabel("(中间价 − theo) / σ")
    axs[0].set_ylabel("报价条数")
    return fig


def fig_arrivals():
    q = quotes().sort_values("c0")
    gap = q.c0.diff().dropna()
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2), layout="constrained")
    ax = axs[0]
    ax.hist(gap, bins=np.arange(7.5, 120.5, 1), color=ps.FILL)
    ax.set_xlabel("相邻两条报价的 c0 间隔（时钟）"); ax.set_ylabel("次数")
    ax.annotate(f"间隔 = 8（背靠背）\n占 {(gap == 8).mean():.0%}", (8, (gap == 8).sum()), xytext=(30, 4200), fontsize=8,
                color=ps.TEXT, arrowprops=dict(arrowstyle="-", color=ps.TEXT2, lw=0.7))
    ax.set_xlim(0, 120)
    ax = axs[1]
    x = np.sort(gap.values - 8)
    surv = 1 - np.arange(len(x)) / len(x)
    ax.semilogy(x, surv, color=ps.BLUE, lw=1.6)
    lam = 1 / (gap[gap > 8] - 8).mean()
    xx = np.linspace(0, 140, 50)
    ax.semilogy(xx, (gap > 8).mean() * np.exp(-lam * xx), color=ps.ORANGE, ls="--", lw=1.2, label="指数分布（对数坐标下是直线）")
    ax.set_xlabel("间隔 − 8"); ax.set_ylabel("P(间隔 − 8 > x)"); ax.legend(fontsize=8)
    ax.set_xlim(0, 140); ax.set_ylim(5e-4, 1.1)
    return fig


def fig_idle_penalty():
    fig, ax = plt.subplots(figsize=(9.6, 3.3), layout="constrained")
    ax.set_xlim(-7.0, 12.8); ax.set_ylim(-3.4, 1.2); ax.axis("off")
    _axis(ax, 0, 12, 0.85)
    rows = [("连续 6 个字段", {2: "6", 3: "order", 4: "sym", 5: "side", 6: "qty", 7: "price"}, [], 7, "价格在 c0+7 上线 → k = 7"),
            ("中间空 1 拍", {1: "6", 3: "order", 4: "sym", 5: "side", 6: "qty", 7: "price"}, [2], 10, "同样 c0+7 上线 → 按 k = 10 算"),
            ("预挂：中间空好几拍", {-3: "6", -2: "order", -1: "sym", 0: "side", 1: "qty", 4: "price"}, [2, 3], 7,
             "c0+4 上线 → 按 k = 7 算")]
    for r, (lab, cells, gaps, k, note) in enumerate(rows):
        y = -0.1 - 1.05 * r
        ax.text(-6.9, y, lab, va="center", fontsize=8, color=ps.TEXT)
        for c, v in cells.items():
            if c >= -3:
                _cell(ax, c, y, v, ps.ORANGE if v == "price" else ps.BLUE, fs=7)
        for c in gaps:
            _cell(ax, c, y, "空闲", ps.BG, tc=ps.TEXT2, ec=ps.MUTED, ls="--", fs=6.6)
        ax.text(8.5, y, note, va="center", fontsize=7.8, color=ps.AQUA if k == 7 else ps.ORANGE)
    ax.text(2.9, -3.25, "规则：订单的 6 个字段之间只要有任何空闲（不论几拍、在哪、几处），交易所就把它当作晚 3 个时钟完成。",
            ha="center", fontsize=7.8, color=ps.TEXT2)
    return fig


def fig_competitor():
    r = pd.read_csv(D / "o5_races.csv.gz")
    r["spr"] = r.sym.map(SPREAD)
    r["es"] = r.edge / r.spr
    r = r[r.tcomp < 16]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    rng = np.random.default_rng(0)
    for s in SYM:
        d = r[r.sym == s]
        ax.scatter(d.es, d.tcomp + rng.uniform(-0.18, 0.18, len(d)), s=3, color=SCOL[s], alpha=0.5, label=s, lw=0)
    th = [(151, 8), (38, 9), (16, 10), (7.4, 11), (1.9, 12), (0.01, 13)]
    xs = [1000, 151, 38, 16, 7.4, 1.9, 0.05]
    for i, (lo, k) in enumerate(th):
        ax.plot([xs[i + 1], xs[i]], [k, k], color=ps.TEXT, lw=1.6)
    ax.set_xscale("log"); ax.set_xlim(0.05, 1500)
    ax.set_xlabel("这场比赛的 edge（以该品种的平均价差为单位，对数）")
    ax.set_ylabel("我们第一次输掉的 k\n= 对手生效时刻")
    ax.legend(fontsize=7.5, markerscale=3, loc="lower left")
    ax.set_yticks(range(7, 16))
    ax.text(200, 8.6, "edge 越大，对手来得越快", fontsize=8, color=ps.TEXT2, ha="center")
    ax = axs[1]
    vc = r.tcomp.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=[ps.ORANGE if k == 7 else ps.FILL for k in vc.index])
    ax.set_xlabel("我们第一次输掉的 k"); ax.set_ylabel("比赛场数")
    ax.text(7, vc.get(7, 0) + 40, "k = 7 输：\n后来查明是\n报价被替换", fontsize=7.4, color=ps.ORANGE, ha="center")
    return fig


def fig_replacement():
    fig, ax = plt.subplots(figsize=(9.6, 3.4), layout="constrained")
    ax.set_xlim(-2.8, 16.8); ax.set_ylim(-3.1, 2.0); ax.axis("off")
    _axis(ax, 0, 16, 1.75, label_every=2, base="c0")
    for i, f in enumerate(FIELDS):
        _cell(ax, i, 1.1, f.replace("_", "\n"), ps.FILL, fs=6.0, h=0.7)
        _cell(ax, i + 8, 1.1, f.replace("_", "\n"), ps.VIOLET, fs=6.0, h=0.7)
    ax.text(-2.7, 1.1, "输入线", va="center", fontsize=8.4, color=ps.TEXT)
    ax.text(3.5, 0.55, "报价 A（LIBAI）", ha="center", fontsize=8, color=ps.BLUE)
    ax.text(11.5, 0.55, "报价 B（还是 LIBAI，背靠背）", ha="center", fontsize=8, color=ps.VIOLET)
    ax.add_patch(Rectangle((-1.5, -0.35), 8.5, 0.4, color=ps.BLUE, alpha=0.55))
    ax.add_patch(Rectangle((7, -0.35), 9.5, 0.4, color=ps.VIOLET, alpha=0.55))
    ax.text(-2.7, -0.15, "交易所里\n挂着的", va="center", fontsize=7.6, color=ps.TEXT)
    ax.text(2.7, -0.15, "A 生效：c0 − 1 起", ha="center", fontsize=7.2, color="white")
    ax.text(11.7, -0.15, "B 生效：c0+7 起（B 的 seq 之前一拍），A 被顶掉", ha="center", fontsize=7.2, color="white")
    for k, y, col, txt in ((6, -1.15, ps.AQUA, "k = 6 的订单：撮合 A ✓"), (7, -1.85, ps.ORANGE, "k = 7 的订单：A 已不在，撮合 B")):
        ax.plot([k, k], [-0.4, y + 0.25], color=col, lw=1.4)
        _cell(ax, k, y, "price", col, fs=7)
        ax.text(k + 0.7, y, txt, va="center", fontsize=7.8, color=col)
    ax.text(7, -2.75, "所谓“k = 7 输掉的快对手”，429 场里每一场都是这种情形：没有更快的人，是目标报价已经被下一条同品种报价换掉了。",
            ha="center", fontsize=7.6, color=ps.TEXT2)
    return fig


def fig_value_by_k():
    labels = ["只有 k≤6\n能赢", "k≤7", "k≤8", "k≤9", "k≤10", "k≤11"]
    vals = [39.6, 29.6, 150.1, 89.2, 37.8, 17.3]
    fig, ax = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    cols = [ps.MUTED, ps.AQUA, ps.BLUE, ps.BLUE, ps.FILL, ps.FILL]
    b = ax.bar(labels, vals, color=cols)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 3, f"${v:.1f}k", ha="center", fontsize=8.4, color=ps.TEXT)
    ax.set_ylabel("全天净值（千美元）")
    ax.set_title("全天 $363.5k 的机会，按“至少要多快才能赢”分桶（全知、扣手续费）", fontsize=9, color=ps.TEXT)
    ax.text(0, 52, "目标报价在 c0+7\n被下一条换掉", ha="center", fontsize=7.2, color=ps.TEXT2)
    return fig


def fig_crossing_example():
    t = pd.read_csv(D / "theo_first30000.csv.gz")
    q = quotes()
    seq = 8
    r = q[q.seq == seq].iloc[0]
    nxt = q[(q.sym == r.sym) & (q.c0 > r.c0)].iloc[0]
    a, b = int(r.c0) - 20, int(nxt.c0) + 10
    fig, ax = plt.subplots(figsize=(9.4, 3.4), layout="constrained")
    cl = np.arange(a, b)
    ax.plot(cl, t.LIBAI[a:b], color=ps.BLUE, lw=1.6, label="LIBAI 的 theo（每个时钟都在动）")
    ax.hlines(r.bid, r.c0 + 7, nxt.c0 - 1, color=ps.ORANGE, lw=2.0, label=f"挂着的 bid = {r.bid}（报价 seq {seq}）")
    ax.axvline(r.c0, color=ps.MUTED, lw=0.8); ax.text(r.c0 + 1, t.LIBAI[a:b].max() + 0.6, "报价到达", fontsize=7.4, color=ps.TEXT2)
    ax.axvline(nxt.c0, color=ps.MUTED, lw=0.8); ax.text(nxt.c0 - 1, t.LIBAI[a:b].max() + 0.6, "下一条 LIBAI\n报价顶掉它", fontsize=7.4,
                                                       color=ps.TEXT2, ha="right")
    fire = 306
    ax.plot([fire], [t.LIBAI[fire]], "o", color=ps.AQUA, ms=7, mec="white", mew=1)
    ax.annotate(f"v5 在时钟 {fire} 决定卖：\nbid − theo = {r.bid - t.LIBAI[fire]:.2f}，乘以数量 {r.bq}\n= ${(r.bid - t.LIBAI[fire]) * r.bq:.0f} 超过门槛",
                (fire, t.LIBAI[fire]), xytext=(r.c0 + 2, t.LIBAI[a:b].min() + 0.05), fontsize=7.6, color=ps.TEXT,
                arrowprops=dict(arrowstyle="-", color=ps.TEXT2, lw=0.7))
    ax.set_xlabel("时钟"); ax.set_ylabel("价格"); ax.legend(fontsize=7.6, loc="upper right")
    return fig


def fig_value_function():
    F, g = 25.0, 1 / 60.0
    es = F + 1 / g
    e = np.linspace(-60, 160, 400)
    V = np.where(e < es, (es - F) * np.exp(g * (e - es)), e - F)
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    ax.plot(e, np.maximum(e - F, 0), color=ps.EDGE, lw=1.2, ls="--", label="现在就打：max(e − 25, 0)")
    ax.plot(e, V, color=ps.BLUE, lw=2.2, label="最优价值 V(e)：该等就等")
    ax.axvline(es, color=ps.ORANGE, lw=1.2)
    ax.text(es + 3, 10, f"门槛 e* = 25 + σq/√(2λ)\n（此例 σq/√(2λ) = 60 → e* = {es:.0f}）", fontsize=8, color=ps.ORANGE)
    ax.annotate("在 e*：V 和直线不但相等（价值匹配），\n而且相切（光滑粘合）", (es, es - F), xytext=(-58, 62), fontsize=7.8,
                color=ps.TEXT, arrowprops=dict(arrowstyle="-", color=ps.TEXT2, lw=0.7))
    ax.set_xlabel("挂着的报价现在的 edge e = (bid − theo) × 数量（美元）"); ax.set_ylabel("价值（美元）")
    ax.legend(fontsize=8, loc="upper left"); ax.set_ylim(-5, 140)
    return fig


def fig_bid_ask():
    q = quotes()
    d = q[q.sym == "LIBAI"].copy()
    d["b"] = d.bid - d.th3; d["a"] = d.ask - d.th3
    spr = 12.0
    mb = d.b.mean()
    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    ax.scatter(d.b, d.a, s=3, color=ps.BLUE, alpha=0.35, lw=0)
    for kap, col in ((0.5, ps.ORANGE),):
        x = mb - kap * spr
        ax.axvline(x, color=col, lw=1.3)
        ax.text(x - 0.5, 16, f"盲打线：bid − theo < 均值 − {kap}×价差", fontsize=7.8, color=col, ha="right")
    ax.axhline(0, color=ps.AQUA, lw=1.1)
    ax.text(14, -1.6, "ask 低于 theo：买入有 edge", fontsize=7.8, color=ps.AQUA, ha="right")
    c = np.corrcoef(d.b, d.a)[0, 1]
    ax.set_xlabel("看到 bid 时：bid − theo"); ax.set_ylabel("两拍后才知道：ask − theo")
    ax.set_title(f"LIBAI：bid 和 ask 的偏差相关系数 {c:.2f}", fontsize=9, color=ps.TEXT)
    ax.set_xlim(-25, 15); ax.set_ylim(-15, 25)
    return fig


def fig_state_evolution():
    s = pd.read_csv(D / "v5_state.csv")
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.0), layout="constrained")
    ax = axs[0]
    ax.plot(s.clock / 1000, s.vs / 1000, "o-", color=ps.AQUA, ms=3, label="卖槽位的累计反事实价值")
    ax.plot(s.clock / 1000, s.vb / 1000, "o-", color=ps.ORANGE, ms=3, label="买槽位（最优 κ）")
    sw = s[s.side == "bid"].clock.min() / 1000
    ax.axvline(sw, color=ps.MUTED, lw=0.8); ax.text(sw + 8, s.vs.max() / 1000 * 0.05, f"{sw - 25:.0f}k–{sw:.0f}k 之间\n换成买槽位", fontsize=7.4, color=ps.TEXT2)
    ax.set_xlabel("时钟（千）"); ax.set_ylabel("千美元"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("LIBAI：选卖还是选买", fontsize=8.6, color=ps.TEXT)
    ax = axs[1]
    ax.step(s.clock / 1000, s.kappa, where="post", color=ps.VIOLET)
    ax.set_xlabel("时钟（千）"); ax.set_ylabel("κ"); ax.set_title("在线选出的 κ", fontsize=8.6, color=ps.TEXT)
    ax = axs[2]
    ax.plot(s.clock / 1000, s.fbe, "o-", color=ps.BLUE, ms=3)
    ax.axhline(s.fbe.mean(), color=ps.MUTED, lw=0.8, ls="--")
    ax.set_xlabel("时钟（千）"); ax.set_ylabel("美元"); ax.set_title(f"空线价值 FB 的在线估计（均值 {s.fbe.mean():.1f}）",
                                                                  fontsize=8.6, color=ps.TEXT)
    return fig


def fig_results():
    names = ["示例\ntake.tpu", "v1\n预挂卖槽位", "v2\n+空线抢单\n+穿越", "v3\n+买方偏差\n+空线价值", "v4\n+第二次机会\n+追单", "v5\n+报价替换"]
    nets = [-54.239, 84.861, 87.791, 103.529, 124.787, 125.420]
    fig, ax = plt.subplots(figsize=(8.6, 3.4), layout="constrained")
    b = ax.bar(names, nets, color=[ps.ORANGE] + [ps.BLUE] * 4 + [ps.AQUA])
    for rect, v in zip(b, nets):
        ax.text(rect.get_x() + rect.get_width() / 2, v + (4 if v > 0 else -12), (f"${v:,.1f}k" if v > 0 else f"−${-v:,.1f}k"), ha="center", fontsize=8.4, color=ps.TEXT)
    ax.axhline(0, color=ps.EDGE, lw=0.8)
    ax.set_ylabel("测试日净利（千美元）"); ax.set_ylim(-70, 145)
    ax.tick_params(axis="x", labelsize=7.6)
    return fig


def fig_v4_steps():
    steps = [("v3", 103.529), ("+第二次机会", 110.647), ("+追单", 115.182), ("+κ 反事实\n封顶", 117.916),
             ("+追单价值\n进反事实", 121.899), ("+按数量\n中止追单", 121.998), ("+对侧穿越\n= v4", 124.787)]
    abl = [("去掉第二次机会", 112.6), ("去掉空线抢单", 113.3), ("去掉追单", 115.9), ("去掉穿越", 117.2),
           ("去掉空线买单", 119.4), ("去掉对侧穿越", 122.0), ("去掉延迟", 123.4)]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.5), layout="constrained")
    ax = axs[0]
    x = np.arange(len(steps))
    ax.plot(x, [v for _, v in steps], "o-", color=ps.BLUE)
    for i, (n, v) in enumerate(steps):
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=7.6, color=ps.TEXT)
    ax.set_xticks(x, [n for n, _ in steps], fontsize=6.8); ax.set_ylabel("净利（千美元）")
    ax.set_title("一个机制一个机制往上加（真实模拟器）", fontsize=8.6, color=ps.TEXT); ax.set_ylim(100, 129)
    ax = axs[1]
    y = np.arange(len(abl))
    ax.barh(y, [124.787 - v for _, v in abl], color=ps.ORANGE)
    ax.set_yticks(y, [n for n, _ in abl], fontsize=7.6); ax.invert_yaxis()
    for i, (_, v) in enumerate(abl):
        ax.text(124.787 - v + 0.2, i, f"−${124.787 - v:.1f}k", va="center", fontsize=7.6, color=ps.TEXT)
    ax.set_xlabel("从 v4 去掉一项后少赚（千美元）"); ax.set_xlim(0, 15)
    ax.set_title("消融：每一项都在干活", fontsize=8.6, color=ps.TEXT)
    return fig


def _box(ax, x, y, text, fc, w=1.9, h=0.7, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ps.EDGE, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=ps.on(fc))


def _arr(ax, p, q, text="", col=None, rad=0.0, fs=6.8, off=(0, 0), at=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=col or ps.TEXT2, lw=1.0,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        mx, my = at if at else ((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1])
        ax.text(mx, my, text, fontsize=fs, color=col or ps.TEXT2, ha="center", va="center")


def fig_state_machine():
    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    ax.set_xlim(-0.4, 13.4); ax.set_ylim(-1.0, 7.4); ax.axis("off")
    P = {"free": (1.0, 3.5), "hdr": (4.2, 5.9), "dfr": (8.3, 6.8), "fbuy": (8.3, 5.25), "staged": (4.2, 1.2),
         "chs": (8.3, 0.0), "busy": (12.0, 3.5)}
    lab = {"free": "free\n线空着", "hdr": "hdr\n已发 6, order", "dfr": "dfr\n槽位品种：等 ask", "fbuy": "fbuy\n任意品种买单",
           "staged": "staged\n槽位挂着等价格", "chs": "chs\n追单：等 bid_qty", "busy": "busy\n正在发字段"}
    col = {"free": ps.NODE, "hdr": ps.FILL, "dfr": ps.FILL, "fbuy": ps.FILL, "staged": ps.VIOLET, "chs": ps.FILL, "busy": ps.NODE}
    W = {"free": 1.9, "hdr": 2.0, "dfr": 2.4, "fbuy": 2.2, "staged": 2.4, "chs": 2.4, "busy": 1.9}
    for k, (x, y) in P.items():
        _box(ax, x, y, lab[k], col[k], w=W[k])
    G = ps.AQUA
    _arr(ax, (1.3, 3.88), (3.5, 5.52), "下一条报价\n的 len 字段", off=(-0.75, 0.3))
    _arr(ax, (5.2, 6.1), (7.1, 6.7), "槽位品种、想买", off=(0.0, 0.3))
    _arr(ax, (5.2, 5.75), (7.2, 5.3), "buyopp", off=(0.1, -0.2))
    _arr(ax, (5.0, 5.52), (11.2, 3.86), "sellopp：任意品种卖", col=G, at=(9.4, 3.95))
    _arr(ax, (4.2, 5.52), (4.2, 1.58), "都不是：补成槽位\n（一分钱不花）", off=(-1.0, 0.6))
    _arr(ax, (9.5, 6.6), (11.75, 3.9), "ask 好：发价格", col=G, off=(0.95, 0.4))
    _arr(ax, (7.3, 6.42), (5.3, 1.58), "ask 不好：停住，\n半张单变成槽位", rad=-0.18, at=(7.5, 2.75))
    _arr(ax, (9.4, 5.1), (11.3, 3.88), "ask 后发价格", col=G, at=(10.1, 4.98))
    _arr(ax, (5.4, 1.35), (11.2, 3.15), "开火：bid 时 / ask 时（第二次机会）\n/ 空闲时（穿越）→ 只发价格", col=G,
         off=(1.0, -0.62))
    _arr(ax, (5.2, 0.85), (7.1, 0.15), "高 bid：用无害价\n关掉槽位（1 份费）", at=(6.95, 0.9))
    _arr(ax, (9.5, 0.2), (11.9, 3.12), "edge 在带内：\n连发卖单", col=G, off=(1.35, -0.25))
    _arr(ax, (7.1, -0.2), (0.9, 3.1), "edge 不在带内：中止，线空出来", rad=-0.32, off=(-1.4, -1.05))
    _arr(ax, (11.05, 3.5), (1.95, 3.5), "字段发完 → 回到 free", off=(3.2, 0.18))
    ax.text(6.5, -0.92, "紫色的 staged 是“预挂槽位”：前 5 个字段已经在线上，只差价格。绿色箭头是真正发出订单的路径。",
            ha="center", fontsize=7.6, color=ps.TEXT2)
    return fig


def fig_line_state():
    s = pd.read_csv(D / "v5_line_state.csv.gz")
    m = {"hdr": "空线（hdr）", "staged": "槽位挂着（staged）", "busy": "正在发单（busy）", "free": "free", "chs": "追单中", "dfr": "等 ask",
         "fbuy": "买单中"}
    vc = s.st.map(lambda x: m.get(x, x)).value_counts()
    fig, ax = plt.subplots(figsize=(6.8, 2.6), layout="constrained")
    ax.barh(vc.index[::-1], vc.values[::-1], color=ps.FILL)
    for i, v in enumerate(vc.values[::-1]):
        ax.text(v + 80, i, f"{v:,}（{v / vc.sum():.0%}）", va="center", fontsize=7.8, color=ps.TEXT)
    ax.set_xlabel("v5 在每条报价的 bid 到达时处于什么状态（17,986 条）"); ax.set_xlim(0, vc.max() * 1.3)
    return fig


def fig_missed():
    cats = [("v4 已拿到的报价", 129.6, ps.AQUA), ("挂 LIBAI 买槽位时\n错过的 GPUNV", 101.6, ps.ORANGE),
            ("LIBAI 卖出", 62.5, ps.ORANGE), ("报价被替换\n（谁都拿不到）", 30.0, ps.MUTED), ("其他", 363.5 - 129.6 - 101.6 - 62.5 - 30.0, ps.FILL)]
    fig, ax = plt.subplots(figsize=(9.4, 1.9), layout="constrained")
    left = 0
    for n, v, c in cats:
        ax.barh([0], [v], left=left, color=c, height=0.55)
        ax.text(left + v / 2, 0, f"{n}\n${v:.1f}k", ha="center", va="center", fontsize=7.4, color=ps.on(c))
        left += v
    ax.set_xlim(0, 363.5); ax.set_yticks([]); ax.set_xlabel("全天 k = 7 全知可拿的净值 $363.5k 去了哪里（千美元）")
    ax.grid(False)
    return fig


def fig_attribution():
    o = pd.read_csv(D / "v5_orders.csv.gz")
    name = {"Sbuy": "槽位 bid 时盲买", "Sbuy9": "第二次机会（ask 时买）", "Ssell": "槽位卖", "Fsell": "空线卖", "Fbuy": "空线买",
            "Fdfr": "空线延迟买", "Xs": "穿越（同侧）", "Xd": "穿越（对侧）", "Xf": "穿越（空线）", "chase": "追单（发出）", "cdump": "追单中止"}
    g = o.groupby("mode").agg(n=("won", "size"), w=("won", "sum")).reindex(list(name)).dropna()
    g.loc["cdump", "w"] = 0
    fig, ax = plt.subplots(figsize=(8.4, 3.4), layout="constrained")
    y = np.arange(len(g))
    ax.barh(y, g.n, color=ps.FILL, label="发出的订单")
    ax.barh(y, g.w, color=ps.BLUE, label="成交的")
    ax.set_yticks(y, [name[m] for m in g.index], fontsize=7.8); ax.invert_yaxis()
    for i, (n, w) in enumerate(zip(g.n, g.w)):
        ax.text(n + 6, i, f"{int(w)}/{int(n)}", va="center", fontsize=7.4, color=ps.TEXT)
    ax.set_xlabel("v5 一整天的订单，按来源"); ax.legend(fontsize=7.6, loc="lower right")
    return fig


ALL = {k: v for k, v in globals().items() if k.startswith("fig_")}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/figs")
    out.mkdir(exist_ok=True)
    for k, f in ALL.items():
        fig = f()
        fig.savefig(out / f"{k}.png")
        plt.close(fig)
        print("ok", k)
