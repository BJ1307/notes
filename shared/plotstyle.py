"""全站统一的作图风格：细线、浅网格、固定配色顺序、中文字体。"""
import matplotlib
import matplotlib.pyplot as plt

# 分类色按固定顺序使用（蓝、橙、青），不循环、不按大小重排
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

matplotlib.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "legend.frameon": False,
    "font.size": 11,
})


def small(figsize=(6.4, 3.4)):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax
