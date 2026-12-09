"""把依赖图画出来：没有依赖的节点在最下面，往上一层是 height 加 1。箭头从依赖指向依赖它的节点，
所以箭头方向就是输出的先后方向。"""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

import plotstyle as ps
from topo import all_nodes, heights


def layout(deps, order_hint=None):
    """每个节点的坐标：y = height；同一层里按 order_hint（缺省：依赖的平均横坐标）从左到右排开，减少交叉。"""
    h = heights(deps)
    nodes = all_nodes(deps)
    layers = {}
    for v in nodes:
        layers.setdefault(h[v], []).append(v)
    pos = {}
    for lev in sorted(layers):
        vs = layers[lev]
        if order_hint:
            vs.sort(key=lambda v: order_hint.index(v) if v in order_hint else 1e9)
        elif lev > 0:
            vs.sort(key=lambda v: sum(pos[d][0] for d in deps.get(v, ())) / max(1, len(deps.get(v, ()))))
        width = len(vs)
        for i, v in enumerate(vs):
            pos[v] = (i - (width - 1) / 2, lev)
    return pos


def draw_dag(ax, deps, pos=None, fill=None, edge_color=None, bad_edges=(), r=0.28, fontsize=12,
             title=None, xpad=0.6):
    """fill[v]：节点填充色（缺省白色）；bad_edges：要标成橙色粗线的边 (d, v)。"""
    pos = pos or layout(deps)
    fill = fill or {}
    for v, ds in deps.items():
        for d in ds:
            bad = (d, v) in bad_edges
            (x0, y0), (x1, y1) = pos[d], pos[v]
            L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            ux, uy = (x1 - x0) / L, (y1 - y0) / L          # 单位方向：箭头从圆边出发、停在圆边
            arr = FancyArrowPatch((x0 + r * ux, y0 + r * uy), (x1 - r * ux, y1 - r * uy),
                                  arrowstyle="-|>", mutation_scale=14, shrinkA=0, shrinkB=0,
                                  color=ps.ORANGE if bad else (edge_color or "#9a9a9a"),
                                  linewidth=2.6 if bad else 1.4, zorder=1)
            ax.add_patch(arr)
    for v, (x, y) in pos.items():
        c = fill.get(v, "white")
        dark = c in (ps.BLUE, ps.ORANGE)
        ax.add_patch(Circle((x, y), r, facecolor=c, edgecolor=ps.TEXT2 if c == "white" else c, linewidth=1.4, zorder=2))
        ax.text(x, y, v, ha="center", va="center", fontsize=fontsize, color="white" if dark else ps.TEXT, zorder=3)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - xpad, max(xs) + xpad)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, color=ps.TEXT)
    return pos


def draw_dag_boxes(ax, deps, pos, label=None, fill=None, bad_edges=(), crit_edges=(), fontsize=10.5):
    """节点名比较长（比如中文）时用方框代替圆圈。箭头自动停在方框边上。
    crit_edges：要加粗标出的边（比如关键路径）。"""
    label = label or {}
    fill = fill or {}
    texts = {}
    for v, (x, y) in pos.items():
        c = fill.get(v, "white")
        dark = c in (ps.BLUE, ps.ORANGE)
        texts[v] = ax.text(x, y, label.get(v, v), ha="center", va="center", fontsize=fontsize,
                           color="white" if dark else ps.TEXT, zorder=3,
                           bbox=dict(boxstyle="round,pad=0.35", facecolor=c,
                                     edgecolor=ps.TEXT2 if c == "white" else c, linewidth=1.2))
    ax.figure.canvas.draw()                       # 先让方框有尺寸，箭头才能裁到方框边上
    for v, ds in deps.items():
        for d in ds:
            hot = (d, v) in crit_edges
            bad = (d, v) in bad_edges
            ax.annotate("", xy=pos[v], xytext=pos[d], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=12, shrinkA=1, shrinkB=1,
                                        color=ps.ORANGE if (hot or bad) else "#a8a8a8",
                                        linewidth=2.4 if (hot or bad) else 1.0,
                                        patchA=texts[d].get_bbox_patch(), patchB=texts[v].get_bbox_patch()))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    ax.axis("off")
    return texts
