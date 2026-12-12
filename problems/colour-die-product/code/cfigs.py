"""三色骰子乘积题的图。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import cdie as C        # noqa: E402


def fig_pmf():
    """X = abc/10 的精确分布，叠上“34.3 减去一个指数分布”的近似。"""
    pmf = C.product_pmf()
    s = C.summary()
    xs = np.array([v / 10 for v in pmf]); ps_ = np.array([float(p) for p in pmf.values()])
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    ax = axs[0]
    ax.bar(xs, ps_, width=0.55, color=ps.FILL, edgecolor=ps.BLUE, lw=0.6)
    for v, lab, col, ls in ((s["mean"], f"均值 {s['mean']:.2f}", ps.ORANGE, "--"), (s["median"], f"中位数 {s['median']:.1f}", ps.AQUA, "--"),
                            (34.3, "上限 34.3（7×7×7/10）", ps.TEXT2, ":")):
        ax.axvline(v, color=col, lw=1.1, ls=ls, label=lab)
    for v in (33.6, 31.5, 34.3):
        p = float(pmf[int(round(v * 10))])
        ax.text(v, p + 0.004, f"{p:.2f}", ha="center", fontsize=7, color=ps.TEXT2)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlabel("X = abc / 10"); ax.set_ylabel("概率"); ax.set_xlim(14, 36.5); ax.set_ylim(0, 0.23)
    ax.set_title("精确分布：右边很陡、左边一条长尾", fontsize=9.5)

    ax = axs[1]
    order = np.argsort(xs)
    cdf = np.cumsum(ps_[order])
    ax.step(xs[order], cdf, where="post", color=ps.BLUE, lw=1.6, label="精确")
    t = np.linspace(0, 34.3, 400)
    ax.plot(t, np.exp(-(34.3 - t) / 4.9), color=ps.ORANGE, lw=1.3, ls="--", label="手算近似：34.3 − 4.9 × 指数(1)")
    ax.set_xlabel("x"); ax.set_ylabel("P(X ≤ x)"); ax.set_xlim(14, 35.5); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("累积分布：手算近似和精确值", fontsize=9.5)
    return fig


def fig_lattice():
    """(a, b) 的概率热图，c = 21 − a − b；等高线是乘积 abc。"""
    pmf = C.multinomial_pmf()
    M = np.full((22, 22), np.nan)
    for (a, b, c), p in pmf.items():
        M[b, a] = float(p)
    fig, ax = plt.subplots(figsize=(5.6, 4.7), layout="constrained")
    im = ax.imshow(M, origin="lower", cmap=ps.SEQ, extent=(-0.5, 21.5, -0.5, 21.5))
    A, B = np.meshgrid(np.arange(22), np.arange(22))
    P = A * B * (21 - A - B); P = np.where(A + B <= 21, P, np.nan)
    cs = ax.contour(A, B, P, levels=[100, 200, 300, 336], colors=[ps.TEXT2, ps.TEXT2, ps.ORANGE, ps.AQUA], linewidths=0.9)
    ax.clabel(cs, fontsize=7, fmt=lambda v: f"abc={v:.0f}")
    for (a, b) in ((7, 7), (8, 7), (8, 6), (7, 6), (7, 8), (6, 8), (6, 7)):
        ax.text(a, b, f"{a*b*(21-a-b)}", ha="center", va="center", fontsize=5.6, color="#0b0b0b" if (a, b) != (7, 7) else ps.ORANGE)
    ax.set_xlim(-0.5, 21.5); ax.set_ylim(-0.5, 21.5)
    ax.set_xlabel("红的个数 a"); ax.set_ylabel("蓝的个数 b")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("概率")
    ax.set_title("中心附近的格子：7,7,7 只有一个，8,7,6 有六个", fontsize=9)
    return fig


def fig_market():
    """左：一个 8 wide 的 market，中心放在哪里时我的期望；右：四种报法的盈亏分布。"""
    mu = C.summary()["mean"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    ax = axs[0]
    c = np.linspace(22, 38, 400)
    for w, col in zip((8, 4, 2), (ps.BLUE, ps.AQUA, ps.ORANGE)):
        ax.plot(c, w / 2 - np.abs(c - mu), color=col, lw=1.4, label=f"{w} wide")
    ax.axhline(0, color=ps.EDGE, lw=0.8); ax.axvline(mu, color=ps.TEXT2, lw=0.8, ls="--")
    ax.axvline(34.3, color=ps.TEXT2, lw=0.8, ls=":")
    ax.text(mu + 0.2, -6.3, f"真实均值 {mu:.2f}", fontsize=8, color=ps.TEXT2)
    ax.text(34.5, 3.2, "7×7×7/10", fontsize=8, color=ps.TEXT2)
    ax.text(mu - 6.8, 2.8, "中心偏低：\n他一定买", fontsize=8, color=ps.TEXT2)
    ax.text(mu + 2.6, -4.6, "中心偏高：\n他一定卖", fontsize=8, color=ps.TEXT2)
    ax.set_xlabel("我报的中心"); ax.set_ylabel("我这一笔的期望"); ax.set_ylim(-7, 4.8); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("强制成交：期望 = 半宽 − |中心 − 均值|", fontsize=9.5)

    ax = axs[1]
    cols = {"naive": ps.MUTED, "median": ps.VIOLET, "fair_random": ps.BLUE, "steer": ps.ORANGE}
    bins = np.arange(-60, 40, 2)
    for k in ("naive", "median", "fair_random"):
        m, sd, out = C.simulate(k, 60_000, seed=3)
        ax.hist(out, bins=bins, histtype="step", color=cols[k], lw=1.4, density=True, label=f"{C.PLANS[k]}（期望 {m:.1f}）")
    m, sd, out = C.simulate("steer", 2000, seed=3)
    ax.axvline(m, color=cols["steer"], lw=2, label=f"{C.PLANS['steer']}（{m:.1f}，没有风险）")
    ax.set_xlabel("四个 market 的总盈亏"); ax.set_ylabel("密度"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("四种报法：引导方向以后盈亏是一个固定的数", fontsize=9.5)
    return fig
