"""全站统一的作图风格：黑色背景、浅色文字、细线、暗色网格、固定配色顺序、中文字体。

配色取自作图规范里为深色背景校准过的一组（蓝、橙、青、紫），已用检验脚本在纯黑背景上验证：
亮度落在深色区间、对比度都超过 3:1、色盲模拟下相邻颜色仍可区分。
"""
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

BG = "#000000"                                        # 图的背景，和网页背景一致
# 分类色按固定顺序使用，不循环、不按大小重排
BLUE, ORANGE, AQUA, VIOLET = "#338ced", "#e76624", "#00a888", "#9887ef"
TEXT, TEXT2, GRID = "#efefef", "#9c9c9c", "#303030"   # 主文字、次要文字（刻度、图例）、网格线
FILL = "#24518a"                                      # 直方图、条形图的柔和填充（深色背景下的"浅蓝"）
FILL_SOFT = "#132a47"                                 # 更淡的蓝底：图里的"输入"框等
NODE = "#151515"                                      # 图里普通节点的底色
EDGE = "#7d7d7d"                                      # 连线、参考线
MUTED = "#5c5c5c"                                     # 更不显眼的辅助线
# 单一色相、从暗到亮的顺序色阶（热图用：越亮数值越大）
SEQ = LinearSegmentedColormap.from_list("seq_blue_dark", ["#0a1626", "#16365e", "#2370cd", "#519ced", "#9dc8f7"])


def on(fill):
    """填充色上的文字颜色：深色/饱和的填充上用白字，亮的填充上用黑字。"""
    return "#0b0b0b" if fill in (AQUA, "#9dc8f7") else ("#ffffff" if fill not in (NODE, BG, FILL_SOFT) else TEXT)


matplotlib.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "text.color": TEXT,
    "axes.titlecolor": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#5a5a5a",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA, VIOLET]),
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "patch.edgecolor": BG,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
    "image.cmap": "seq_blue_dark",
    "font.size": 11,
})
matplotlib.colormaps.register(SEQ, force=True)


def small(figsize=(6.4, 3.4)):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax
