# -*- coding: utf-8 -*-
# Demo: 画“MAE Loss vs 参数量(K)”的实验散点图（带标签），效果类似你给的图
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# def plot_with_legend_box():
#     # 你可以在这里改数据：name, x(MAE), y(params K), color, marker, text_offset(dx, dy)
#     points = [
#         # dict(name="STGCN",    x=16.87, y=1144,  c="#ff7f0e", m=".",  off=(0.02,  60)),
#         # dict(name="AGCRN",   x=16.20, y=1986,  c="#d64b23", m="p",  off=(0.02, -80)),
#         dict(name="GWNet",    x=14.58, y=3180,  c="#17becf", m="o",  off=(0.02,  70)),
#         dict(name="Transformer",     x=14.19, y=2524,  c="#bcbd22", m="d",  off=(0.02,  70)),
#         dict(name="TTS_AMP",   x=14.17, y=1526,  c="#1f77b4", m=">",  off=(0.02,  50)),
#         dict(name="T&S_AMP",  x=14.19, y=1442,  c="#7f7f7f", m="<",  off=(0.02, -60)),
#         dict(name="HDTTS_AMP",    x=14.15, y=1796,  c="#ca9424", m="s",  off=(0.02, -60)),
#         dict(name="SAMOE_A", x=13.88, y=4288, c="#2ca02c", m="v",  off=(-0.22, -70)),
#         dict(name="SAMOE_G", x=14.04, y=5248, c="#aa1a7d", m="D", off=(0.02, -60)),
#         dict(name="SAMOE_HD", x=13.98, y=1804, c="#9467bd", m="h", off=(0.02, -60)),
#     ]
#
#     fig, ax = plt.subplots(figsize=(8, 6.5), dpi=140)
#
#     # 背景/网格（接近论文图风格）
#     ax.set_facecolor("#f7f4e8")
#     ax.grid(True, which="major", linewidth=0.8, alpha=0.55)
#
#     # 画点（不再在点旁边写文字）
#     for p in points:
#         ax.scatter(p["x"], p["y"], s=70, c=p["c"], marker=p["m"], edgecolors="none", zorder=3)
#
#     # 用“自定义 legend handles”把每个方法做成一行（带对应 marker/color）
#     handles = [
#         Line2D(
#             [0], [0],
#             marker=p["m"],
#             color="none",
#             markerfacecolor=p["c"],
#             markeredgecolor="none",
#             markersize=8,
#             linestyle="None",
#             label=p["name"],
#         )
#         for p in points
#     ]
#
#     # 小框列在 loc='best'
#     leg = ax.legend(
#         handles=handles,
#         loc="best",
#         frameon=True,
#         framealpha=0.92,
#         fancybox=True,
#         borderpad=0.7,
#         labelspacing=0.45,
#         handletextpad=0.5,
#         fontsize=9,
#         ncol=2,  # 需要分列就改成 2/3...
#         title=None
#     )
#     leg.get_frame().set_edgecolor("#777777")
#     leg.get_frame().set_linewidth(0.9)
#
#     # 坐标轴设置（按你示例的大致范围）
#     ax.set_xlabel("MAE Loss", fontsize=22, fontweight='bold')
#     ax.set_ylabel("GPU Memory / MB", fontsize=22, fontweight='bold')
#     ax.set_xlim(13.8, 14.75)
#     ax.set_ylim(0, 6000)
#
#     for spine in ax.spines.values():
#         spine.set_linewidth(1.0)
#         spine.set_color("#777777")
#
#     plt.tight_layout()
#     plt.show()
#
#
# if __name__ == "__main__":
#     plot_with_legend_box()

# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_with_legend_box(
    scatter_size=90,     # 图中点的大小（越大越显眼）
    legend_marker_size=9,# legend 里marker大小
    axis_fontsize=12,    # 坐标轴标题字号
    tick_fontsize=10,    # 坐标轴刻度字号
    legend_fontsize=10,  # legend 字号
    title_fontsize=12,   # legend标题字号（如用到）
):
    points = [
        # dict(name="STGCN",    x=16.87, y=1144,  c="#ff7f0e", m=".",  off=(0.02,  60)),
        # dict(name="AGCRN",   x=16.20, y=1986,  c="#d64b23", m="p",  off=(0.02, -80)),
        dict(name="GWNet", x=14.58, y=3180, c="#17becf", m="o", off=(0.02, 70)),
        dict(name="Transformer", x=14.19, y=2524, c="#bcbd22", m="d", off=(0.02, 70)),
        dict(name="TTS_AMP", x=14.17, y=1526, c="#1f77b4", m=">", off=(0.02, 50)),
        dict(name="T&S_AMP", x=14.19, y=1442, c="#7f7f7f", m="<", off=(0.02, -60)),
        dict(name="HDTTS_AMP", x=14.15, y=1796, c="#ca9424", m="s", off=(0.02, -60)),
        dict(name="SAMOE_A", x=13.88, y=4288, c="#2ca02c", m="v", off=(-0.22, -70)),
        dict(name="SAMOE_G", x=14.04, y=5248, c="#aa1a7d", m="D", off=(0.02, -60)),
        dict(name="SAMOE_HD", x=13.98, y=2326, c="#9467bd", m="h", off=(0.02, -60)),
    ]
    points = [
        # dict(name="STGCN",    x=16.87, y=1144,  c="#ff7f0e", m=".",  off=(0.02,  60)),
        # dict(name="AGCRN",   x=16.20, y=1986,  c="#d64b23", m="p",  off=(0.02, -80)),
        dict(name="GWNet", x=14.58, y=12.54, c="#17becf", m="o", off=(0.02, 70)),
        dict(name="Transformer", x=14.19, y=12.93, c="#bcbd22", m="d", off=(0.02, 70)),
        dict(name="TTS_AMP", x=14.17, y=32.75, c="#1f77b4", m=">", off=(0.02, 50)),
        dict(name="T&S_AMP", x=14.19, y=8.92, c="#7f7f7f", m="<", off=(0.02, -60)),
        dict(name="HDTTS_AMP", x=14.15, y=22.89, c="#ca9424", m="s", off=(0.02, -60)),
        dict(name="SAMOE_A", x=13.88, y=6.18, c="#2ca02c", m="v", off=(-0.22, -70)),
        dict(name="SAMOE_G", x=14.04, y=7.51, c="#aa1a7d", m="D", off=(0.02, -60)),
        dict(name="SAMOE_HD", x=13.98, y=19.54, c="#9467bd", m="h", off=(0.02, -60)),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=330)

    ax.set_facecolor("#f7f4e8")
    ax.grid(True, which="major", linewidth=0.8, alpha=0.55)

    # 点大小：s=scatter_size
    for p in points:
        ax.scatter(p["x"], p["y"], s=scatter_size, c=p["c"], marker=p["m"],
                   edgecolors="none", zorder=3)

    # legend handles：markersize=legend_marker_size
    handles = [
        Line2D(
            [0], [0],
            marker=p["m"],
            color="none",
            markerfacecolor=p["c"],
            markeredgecolor="none",
            markersize=legend_marker_size,
            linestyle="None",
            label=p["name"],
        )
        for p in points
    ]

    leg = ax.legend(
        handles=handles,
        loc="best",
        frameon=True,
        framealpha=0.92,
        fancybox=True,
        borderpad=0.7,
        labelspacing=0.45,
        handletextpad=0.5,
        fontsize=legend_fontsize,
        ncol=1,
        title=None,  # 如果想加标题：title="Methods"
        title_fontsize=title_fontsize,
    )
    leg.get_frame().set_edgecolor("#777777")
    leg.get_frame().set_linewidth(0.9)

    ax.set_xlabel("MAE Loss", fontsize=32, fontweight='bold')
    # ax.set_ylabel("GPU Memory / MB", fontsize=32, fontweight='bold')
    ax.set_ylabel("Running Speed / it/s", fontsize=32, fontweight='bold')

    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)

    ax.set_xlim(13.8, 14.8)
    ax.set_ylim(4, 38)
    # ax.set_ylim(1000, 6000)
    ax.tick_params(axis="x", labelsize=22)
    ax.tick_params(axis="y", labelsize=22)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#777777")

    plt.tight_layout()
    # plt.show()
    fig.savefig('/home/wangyiming/fig/Complex-Speed.pdf', bbox_inches='tight')



if __name__ == "__main__":
    # 你要调大/调小就改这些参数
    plot_with_legend_box(
        scatter_size=666,       # 点更大
        legend_marker_size=16,  # legend marker更大
        axis_fontsize=13,
        tick_fontsize=14,
        legend_fontsize=19,
    )
