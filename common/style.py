"""统一绘图样式：配色、字体、坐标轴。

配色取自经 CVD（色盲）校验的固定色序，按系列身份固定使用，不按排名/大小重排。
浅色表面 #fcfcfb；网格与坐标轴为浅色细线，文字使用中性墨色而非系列色。
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# 分类色序（固定顺序，永不循环使用）
SERIES = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#6250d6",  # 7 violet
    "#e34948",  # 8 red
]

# 顺序色阶（单色相 蓝，浅->深）
BLUE_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
]
SEQUENTIAL = ListedColormap(BLUE_STEPS, name="seq_blue")
# 发散色阶：蓝 <-> 中性灰 <-> 红（两极冷暖对立，中点读作“零”）
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#2a78d6", "#9ec5f4", "#f0efec",
                     "#f2a3a2", "#e34948", "#b02625"]
)


def apply_style():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 10.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })


def tidy(ax, title=None, xlabel=None, ylabel=None, grid_axis="y"):
    """收敛的坐标轴：只保留底部/左侧轴线，网格为浅色细线。"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if grid_axis == "y":
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
    elif grid_axis == "x":
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
    elif grid_axis == "both":
        ax.grid(True, axis="both")
    else:
        ax.grid(False)
    if title:
        ax.set_title(title, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return ax


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path
