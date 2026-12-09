"""讲义里画网格的小工具（深色主题）。"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import plotstyle as ps

WATER = ps.FILL_SOFT          # 普通的水（以及还没被标成外海的水）
OCEAN = ps.FILL               # 被标成外海的水
LAND = "#8a8a8a"              # 还没处理的陆地
SUNK = "#2a2a2a"              # 已经访问过、被"沉没"的格子
PAD = "#0b1830"               # 外面包的一圈水
ISLE = [ps.BLUE, ps.ORANGE, ps.AQUA, ps.VIOLET]   # 不同岛屿：按扫描顺序依次取色


def draw(ax, grid, colors=None, text=None, title=None, pad=False, fontsize=9, edge=ps.BG):
    """grid: 行列表。colors[r][c] 覆盖默认颜色；text[r][c] 写在格子中间（None 不写）。pad=True 时最外一圈画成 PAD 色。"""
    R = len(grid); C = len(grid[0]) if R else 0
    for r in range(R):
        for c in range(C):
            v = grid[r][c]
            col = colors[r][c] if colors and colors[r][c] else (
                LAND if v == 0 else OCEAN if v == 2 else WATER)
            if pad and (r in (0, R - 1) or c in (0, C - 1)) and not (colors and colors[r][c]):
                col = PAD if v == 1 else col
            ax.add_patch(Rectangle((c, R - 1 - r), 1, 1, facecolor=col, edgecolor=edge, lw=1.2))
            t = text[r][c] if text else None
            if t is not None and t != "":
                ax.text(c + 0.5, R - 0.5 - r, str(t), ha="center", va="center", fontsize=fontsize, color=ps.on(col))
    ax.set_xlim(0, C); ax.set_ylim(0, R); ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(C)]); ax.set_xticklabels(range(C), fontsize=7, color=ps.TEXT2)
    ax.set_yticks([R - 0.5 - i for i in range(R)]); ax.set_yticklabels(range(R), fontsize=7, color=ps.TEXT2)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color=ps.TEXT)


def island_colors(grid, comps):
    """comps: 每座岛的坐标列表（按扫描顺序）。返回颜色表，第 k 座岛用 ISLE[k % 4]。"""
    R = len(grid); C = len(grid[0])
    col = [[None] * C for _ in range(R)]
    for k, cells in enumerate(comps):
        for r, c in cells:
            col[r][c] = ISLE[k % len(ISLE)]
    return col


def legend(ax, items, y=-0.08, ncol=4):
    """items: [(颜色, 文字)]，画在坐标轴下方。"""
    hs = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=ps.BG) for c, _ in items]
    ax.legend(hs, [t for _, t in items], loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
              frameon=False, fontsize=8, handlelength=1.2, labelcolor=ps.TEXT)


def figure(n, w=3.0, h=3.0):
    fig, axs = plt.subplots(1, n, figsize=(w * n, h), layout="constrained")
    return fig, ([axs] if n == 1 else list(axs))
