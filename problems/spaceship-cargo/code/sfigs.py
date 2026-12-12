"""太空飞船这道题的图。"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import plotstyle as ps  # noqa: E402
import ships as S       # noqa: E402


def fig_cargo(full, s):
    bins = [0, 25, 50, 75, 100, 125, 150, 175, 200]
    sv = S.survival_by_cargo(full, bins)
    mid = (np.array(bins[:-1]) + np.array(bins[1:])) / 2
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.4), layout="constrained")
    ax = axs[0]
    ax.bar(mid, sv.rate, width=22, color=ps.FILL)
    for x, r, b in zip(mid, sv.rate, sv.back):
        ax.text(x, r + 0.01, f"{b}", ha="center", fontsize=7.6, color=ps.TEXT)
    ax.set_xlabel("载货量"); ax.set_ylabel("回来的比例（柱上数字是回来的艘数）")
    ax.set_title("发出时载货量均匀，所以能算出各段的生还率", fontsize=8.8, color=ps.TEXT)
    ax = axs[1]
    ax.plot(mid, sv.pirates_survivors, "o-", color=ps.ORANGE, label="回来的船平均遇到几次海盗")
    big = S.launch(200000, np.random.default_rng(5).integers(0, 201, 200000), 100, seed=6)
    g = big.groupby(pd.cut(big.cargo, bins, include_lowest=True), observed=True).pirates.mean()
    ax.plot(mid, g.values, "s--", color=ps.BLUE, label="所有发出的船（真实值 0.01 × 载货量）")
    ax.set_xlabel("载货量"); ax.set_ylabel("平均海盗次数"); ax.legend(fontsize=7.6)
    return fig


def fig_junk(s):
    big = S.launch(300000, np.random.default_rng(8).integers(0, 201, 300000), 100, seed=9)
    bs = big[big.alive & (big.pirates == 0) & (big.junk > 0)]
    fig, ax = plt.subplots(figsize=(7.4, 3.3), layout="constrained")
    t = S.junk_per_hit(s)
    ax.plot(t.index, t["mean"], "o", color=ps.ORANGE, ms=8, label="212 艘样本")
    for k, (m, c) in t.iterrows():
        ax.text(k + 0.08, m, f"n={int(c)}", fontsize=7.6, color=ps.TEXT2, va="center")
    g = bs.assign(ph=(100 - bs.hp) / bs.junk).groupby("junk").ph.mean()
    ax.plot(g.index[:4], g.values[:4], "s--", color=ps.BLUE, label="大样本（30 万艘）")
    ax.axhline(34, color=ps.AQUA, lw=1, ls=":")
    ax.text(3.6, 34.6, "真实均值 34", fontsize=7.6, color=ps.AQUA)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("碎片次数（只看没遇到海盗、回来的船）"); ax.set_ylabel("平均每次碎片伤害")
    ax.legend(fontsize=7.8, loc="lower left")
    return fig


def fig_collider():
    rng = np.random.default_rng(11)
    n = 6000
    jd = np.where(rng.random(n) < 0.5, rng.normal(34, 8, n), 0) + np.where(rng.random(n) < 0.3, rng.normal(34, 8, n), 0)
    pdm = rng.uniform(20, 100, n)
    alive = jd + pdm < 100
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained")
    ax = axs[0]
    ax.scatter(jd[~alive], pdm[~alive], s=3, color=ps.MUTED, alpha=0.5, lw=0, label="沉了（数据里看不到）")
    ax.scatter(jd[alive], pdm[alive], s=3, color=ps.BLUE, alpha=0.7, lw=0, label="回来了")
    xx = np.linspace(0, 100, 10)
    ax.plot(xx, 100 - xx, color=ps.ORANGE, lw=1.4)
    ax.text(62, 44, "碎片 + 海盗 = 100", fontsize=7.8, color=ps.ORANGE, rotation=-38)
    ax.set_xlim(-3, 100); ax.set_ylim(15, 105)
    ax.set_xlabel("碎片总伤害"); ax.set_ylabel("这一次海盗的伤害"); ax.legend(fontsize=7.4, loc="upper right", markerscale=3)
    ax = axs[1]
    J = np.linspace(0, 80, 81)
    ax.plot(J, (20 + np.minimum(100, 100 - J)) / 2, color=ps.BLUE, label="理论：U(20,100) 截在 100 − 碎片以下的均值")
    for k, (v, lab) in enumerate(((60, "0 次碎片"), (42.4, "1 次"), (21.9, "2 次"))):
        ax.plot([34 * k], [v], "o", color=ps.ORANGE, ms=8)
        ax.text(34 * k + 2, v + 2, f"{lab}：{v}", fontsize=7.8, color=ps.TEXT)
    ax.set_xlabel("碎片总伤害（1 次约 34，2 次约 68）"); ax.set_ylabel("回来的船里，海盗的平均伤害")
    ax.legend(fontsize=7.4, loc="lower left")
    return fig


def fig_mle(s, q):
    from scipy.stats import poisson
    bs = np.linspace(0.002, 0.025, 200)
    k = s.pirates.clip(upper=len(q) - 1).to_numpy(); c = s.cargo.to_numpy()
    ll = []
    for b in bs:
        pk = poisson.pmf(np.arange(len(q))[None, :], (b * c)[:, None]) * q[None, :]
        ll.append(np.sum(np.log(pk[np.arange(len(k)), k] / pk.sum(1))))
    ll = np.array(ll)
    bhat, naive = S.fit_pirate_rate(s, q)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    ax.plot(bs * 100, ll - ll.max(), color=ps.BLUE)
    ax.axvline(bhat * 100, color=ps.BLUE, lw=1, ls="--"); ax.text(bhat * 100 + 0.05, -9, f"修正后 {bhat * 100:.2f}", color=ps.BLUE, fontsize=8)
    ax.axvline(naive * 100, color=ps.ORANGE, lw=1, ls="--"); ax.text(naive * 100 + 0.05, -14, f"直接平均 {naive * 100:.2f}", color=ps.ORANGE, fontsize=8)
    ax.axvline(1.0, color=ps.AQUA, lw=1, ls=":"); ax.text(1.03, -4, "真实 1.00", color=ps.AQUA, fontsize=8)
    ax.set_ylim(-20, 1); ax.set_xlabel("每 100 单位货物引来的海盗次数"); ax.set_ylabel("对数似然（减去最大值）")
    return fig


def fig_landscape(B):
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.4), layout="constrained")
    ax = axs[0]
    for (js, t), c in zip(((False, 0), (False, 1), (False, 2), (False, 3), (True, 2)), (ps.MUTED, ps.VIOLET, ps.BLUE, ps.AQUA, ps.ORANGE)):
        d = B[(B.junk_shield == js) & (B.ast == t)].groupby("cargo").delivered.max()
        ax.plot(d.index, d.values, color=c, lw=1.5, label=f"{t} 个小行星护盾" + ("、碎片护盾" if js else ""))
    ax.set_xlabel("载货量（其余预算最优分配）"); ax.set_ylabel("每艘平均送到的货"); ax.legend(fontsize=7.2)
    ax = axs[1]
    top = B.head(12).iloc[::-1]
    lab = [f"护盾{r.ast} 炮{r.cannons} HP{r.hp} 货{r.cargo}" + (" 力场" if r.junk_shield else "") for r in top.itertuples()]
    ax.barh(range(len(top)), top.delivered, color=ps.FILL)
    ax.set_yticks(range(len(top)), lab, fontsize=7.2); ax.set_xlim(top.delivered.min() - 1, top.delivered.max() + 0.3)
    ax.set_xlabel("每艘平均送到的货（前 12 名）")
    return fig


def fig_simple():
    hp = np.arange(1, 300)
    fig, ax = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    e = [(300 - h) * S.simple_survival(h, 0, 0, 0) for h in hp]
    e1 = [(280 - h) * S.simple_survival(h, 0, 1, 0) if h < 280 else np.nan for h in hp]
    ax.plot(hp, e, color=ps.BLUE, label="不买道具")
    ax.plot(hp, e1, color=ps.ORANGE, label="买 1 个推进器")
    for h, t in ((21, "21：扛住一次海盗"), (33, "33：扛住碎片"), (53, "53：海盗 + 碎片")):
        ax.axvline(h, color=ps.MUTED, lw=0.7, ls=":")
        ax.text(h + 2, 60 + h, t, fontsize=7.4, color=ps.TEXT2)
    ax.set_xlim(0, 200); ax.set_ylim(50, 270)
    ax.set_xlabel("HP（剩下的点数全部装货）"); ax.set_ylabel("每艘平均送到的货")
    ax.legend(fontsize=7.8)
    return fig


def fig_trials(obs, est):
    from scipy.stats import poisson
    e1, e2, e4 = obs["E1"], obs["E2"], obs["E4"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    ax = axs[0]
    k = np.arange(0, 8)
    cnt = e1.junk.value_counts().reindex(k, fill_value=0) / len(e1)
    ax.bar(k - 0.18, cnt, width=0.36, color=ps.FILL, label="E1 碎片次数")
    ax.bar(k + 0.18, poisson.pmf(k, est["lam_j"]), width=0.36, color=ps.ORANGE, label=f"Poisson({est['lam_j']:.2f})")
    ca = e1.asteroids.value_counts().reindex(k, fill_value=0) / len(e1)
    ax.plot(k, ca, "o-", color=ps.AQUA, ms=4, label="E1 小行星（用掉的推进器）")
    ax.set_xlabel("次数"); ax.set_ylabel("比例"); ax.legend(fontsize=7)
    ax = axs[1]
    loss = 200 - e1.hp
    jit = e1.junk + np.random.default_rng(0).uniform(-0.15, 0.15, len(e1))
    ax.scatter(jit, loss, s=2, color=ps.BLUE, alpha=0.25, lw=0)
    xx = np.arange(0, 8)
    ax.plot(xx, est["mu_j"] * xx, color=ps.ORANGE, lw=1.5, label=f"斜率 {est['mu_j']:.1f}")
    ax.set_xlabel("E1 碎片次数"); ax.set_ylabel("掉的血（200 − HP）"); ax.legend(fontsize=7.5)
    ax = axs[2]
    one = e2[(e2.pirates == 1) & (e2.junk == 0)]
    one4 = e4[(e4.pirates == 1) & (e4.junk == 0)]
    ax.hist(200 - one.hp, bins=np.arange(0, 105, 4), color=ps.FILL, label="E2：没有炮")
    ax.hist(180 - one4.hp, bins=np.arange(0, 105, 4), histtype="step", lw=1.6, color=ps.ORANGE, label="E4：4 门炮")
    ax.set_xlabel("只挨了一次海盗、没碰到碎片：掉的血"); ax.set_ylabel("艘数"); ax.legend(fontsize=7.5)
    return fig


def fig_flow():
    """考场流程图：左列第一部分，中列第二部分，右列是检查点（检查什么、不对怎么改）。"""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10.6, 7.8), layout="constrained")
    ax.set_xlim(0, 104); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, t, c=ps.NODE, ec=ps.EDGE, fs=8.2, color=ps.TEXT):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=c, ec=ec, lw=1))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=color, linespacing=1.3)

    def arrow(x0, y0, x1, y1, c=ps.MUTED, cs="arc3"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=1, shrinkB=1, connectionstyle=cs))

    ax.text(13, 98, "第一部分：212 艘幸存者的 CSV", ha="center", fontsize=9.2, color=ps.BLUE, weight="bold")
    p1 = [("1 看数据\ndescribe()：asteroids 全是 0", 88), ("2 碎片伤害\n没海盗的船，按次数分组", 74),
          ("3 海盗伤害\n扣掉碎片，按碎片次数分组\n→ 60、40、20 多", 59), ("4 货量\n分段看生还率、海盗次数", 44),
          ("5 讲清楚截断\n记下要带到第二部分的数", 30)]
    for i, (t, y) in enumerate(p1):
        box(13, y, 23, 9, t)
        if i:
            arrow(13, p1[i - 1][1] - 4.8, 13, y + 4.8)
    arrow(24.8, 30, 34.5, 89, ps.BLUE)

    ax.text(50, 98, "第二部分：预算 300、试发 5 次", ha="center", fontsize=9.2, color=ps.ORANGE, weight="bold")
    p2 = [("6 开场：目标 = 每艘平均送到的货\n说出 5 次试发的计划", 89), ("7 E1：空船、HP 200、5 个推进器", 79),
          ("8 E2：货 100、HP 200", 69), ("9 E3：货 50、HP 250", 59), ("10 E4：货 100、HP 180、4 门炮", 49),
          ("11 先粗算，再写模拟器", 39), ("12 网格搜索所有配置", 29), ("13 E5：试跑最优配置，对账", 19),
          ("14 最终配置 + 一句话汇报", 8)]
    for i, (t, y) in enumerate(p2):
        h = 7.4 if i == 0 else 6
        box(50, y, 29, h, t)
        if i:
            prev_h = 7.4 if i == 1 else 6
            arrow(50, p2[i - 1][1] - prev_h / 2 - 0.4, 50, y + h / 2 + 0.4)
    checks = [(79, "检查：空船有海盗吗？回来的 ≈ 100% 吗？", "有海盗 → 次数 = 常数 + b × 货"),
              (69, "检查：生还率 ≈ e^(−λa) × 0.89？掉血平不平？", "高很多 → 小行星只掉血；不平 → 用实测分布"),
              (59, "检查：海盗次数 ÷ 货 和 E2 一样吗？", "不一样 → 不是正比，按实测拟合"),
              (49, "检查：掉血 ≈ E2 × 0.656 吗？", "≈ 1 倍 → 炮没用，不买"),
              (19, "检查：实际送到 ≈ 模型预测吗？", "差很多 → 用 E5 反推出错的参数，再搜一次")]
    for y, q, fix in checks:
        box(84, y, 33, 7.4, q + "\n" + fix, c=ps.BG, ec=ps.ORANGE, fs=7.1)
        arrow(65, y, 67, y, ps.ORANGE)
    arrow(75, 22.8, 64.8, 29, ps.ORANGE, cs="arc3,rad=0.25")
    return fig


def fig_variants(base, alt):
    """四种“不对劲”在试发数据里长什么样。base / alt：dict，键 e1、e2、e2_pir（单次海盗掉血）、e4_ratio 等。"""
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 6.4), layout="constrained")
    k = np.arange(0, 6)
    ax = axs[0, 0]
    for d, c, lab, off in ((base["e1"], ps.FILL, "本页的规则", -0.18), (alt["A_e1"], ps.ORANGE, "A：空船也有海盗", 0.18)):
        ax.bar(k + off, d.pirates.value_counts().reindex(k, fill_value=0) / len(d), width=0.36, color=c, label=lab)
    ax.set_title("E1（空船）回来的船遇到几次海盗", fontsize=8.8, color=ps.TEXT); ax.set_xlabel("海盗次数"); ax.legend(fontsize=7.4)
    ax = axs[0, 1]
    for d, c, lab, off in ((base["e2"], ps.FILL, "本页的规则", -4), (alt["B_e2"], ps.ORANGE, "B：小行星每颗掉 40 血", 4)):
        cl = d[(d.pirates == 0) & (d.junk == 0)].hp.value_counts().sort_index()
        ax.bar(cl.index + off, cl.values, width=8, color=c, label=lab)
    ax.set_title("E2 里既没海盗也没碎片的船：剩多少 HP", fontsize=8.8, color=ps.TEXT); ax.set_xlabel("剩余 HP"); ax.legend(fontsize=7.4)
    ax = axs[1, 0]
    bins = np.arange(0, 105, 4)
    ax.hist(base["pir"], bins=bins, color=ps.FILL, label="本页的规则：20 到 100 均匀")
    ax.hist(alt["D_pir"], bins=bins, histtype="step", lw=1.6, color=ps.ORANGE, label="D：均值 60 的正态")
    ax.set_title("E2 里只挨一次海盗、没碰碎片：掉的血", fontsize=8.8, color=ps.TEXT); ax.set_xlabel("掉的血"); ax.legend(fontsize=7.4)
    ax = axs[1, 1]
    ax.hist(base["pir4"], bins=bins, color=ps.FILL, label="本页的规则：4 门炮后 13 到 66")
    ax.hist(alt["C_pir4"], bins=bins, histtype="step", lw=1.6, color=ps.ORANGE, label="C：炮没用，还是 20 到 100")
    ax.set_title("E4（4 门炮）里只挨一次海盗：掉的血", fontsize=8.8, color=ps.TEXT); ax.set_xlabel("掉的血"); ax.legend(fontsize=7.4)
    return fig
