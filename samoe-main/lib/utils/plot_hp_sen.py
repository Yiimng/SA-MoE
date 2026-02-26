# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# import numpy as np
#
# def map_to_span(z, src_min, src_max, dst_min, dst_max):
#     z = np.asarray(z, dtype=float)
#     return (z - src_min) * (dst_max - dst_min) / (src_max - src_min) + dst_min
#
# def draw_fake_zaxis(ax, x, y, z_plot_min, z_plot_max,
#                     tick_values_real, real_min, real_max,
#                     tick_dx=0.15, fontsize=11, label=None):
#     # 画“轴线”
#     ax.plot([x, x], [y, y], [z_plot_min, z_plot_max], color='black', linewidth=1)
#
#     # 画刻度 + 刻度文字（tick_values_real 是真实值）
#     for tv in tick_values_real:
#         zt = map_to_span(tv, real_min, real_max, z_plot_min, z_plot_max)
#         ax.plot([x, x - tick_dx], [y, y], [zt, zt], color='black', linewidth=1)
#         ax.text(x - 2*tick_dx, y, zt, f"{tv:g}", ha='right', va='center', fontsize=fontsize)
#
#     if label:
#         ax.text(x, y, z_plot_max + (z_plot_max - z_plot_min)*0.05,
#                 label, ha='center', va='bottom', fontsize=fontsize)
#
# def plot_filled_line(x, y, z, color, label, z_base=5.0):
#     # 创建面（连接折线与底面的投影）
#     # air 15.65 nyc 5.1
#     for i in range(len(x)-1):
#         verts = [[(x[i], y[i], z_base),
#                   (x[i], y[i], z[i]),
#                   (x[i+1], y[i+1], z[i+1]),
#                   (x[i+1], y[i+1], z_base)]]# 4个顶点构成一个垂直于底面的矩形
#         poly = Poly3DCollection(verts, color=color, alpha=0.6, edgecolor='none')
#         ax.add_collection3d(poly)
#     # 绘制折线
#     ax.plot3D(x, y, z, marker='o', color=color, markersize=0)
#     ax.plot3D([0.,0.,1.0,1.0],[y[0],y[0],y[0],y[0]], [z[0],z_base,z_base,z[-1]], marker='o' ,color=color, markersize=0)
#     ax.scatter(x, y, z, color='black', edgecolors='black', marker='o', s=40, zorder=5)
#
# # def plot_filled_line(x, y, z, color, base_z):
# #     for i in range(len(x)-1):
# #         verts = [[(x[i],   y[i],   base_z),
# #                   (x[i],   y[i],   z[i]),
# #                   (x[i+1], y[i+1], z[i+1]),
# #                   (x[i+1], y[i+1], base_z)]]
# #         poly = Poly3DCollection(verts, color=color, alpha=0.6, edgecolor='none')
# #         ax.add_collection3d(poly)
# #
# #     ax.plot3D(x, y, z, color=color)
# #     ax.scatter(x, y, z, color='black', edgecolors='black', s=40, zorder=5)
# #
# #     # 底边辅助线（如果你还想保留）
# #     ax.plot3D([x[0], x[0], x[-1], x[-1]], [y[0]]*4,
# #               [z[0], base_z, base_z, z[-1]], color=color)
#
#
#
# # x = [0, 0.25, 0.5, 0.75, 1.0]
# # y_t1 = [1, 1, 1, 1, 1]
# # y_t3 = [2, 2, 2, 2, 2]
# # y_st03 = [3, 3, 3, 3, 3]
# # y_st1 = [4, 4, 4, 4, 4]
# # Citeseer_t1 = [15.80, 15.73, 15.70, 15.78, 15.82]
# # Citeseer_t3 = [16.56, 16.47, 16.34, 16.44, 16.47]
# # Citeseer_st03 = [16.97, 16.94, 16.86, 16.81, 16.88]
# # Citeseer_st1 = [18.39, 18.26, 18.18, 18.12, 18.21]
# # Citeseer_t3 = map_to_span(Citeseer_t3, 16.30, 16.60, 15.65, 15.90)
# # Citeseer_st03 = map_to_span(Citeseer_st03, 16.80, 17.0, 15.65, 15.90)
# # Citeseer_st1 = map_to_span(Citeseer_st1, 18.10, 18.40, 15.65, 15.90)
#
# # Citeseer_t1 = [5.37, 5.13, 5.25, 5.24, 5.54]
# # Citeseer_t3 = [6.51, 6.34, 6.64, 6.69, 7.03]
# # Citeseer_st03 = [7.47, 7.27, 7.19, 7.51, 7.85]
# # Citeseer_st1 = [10.02, 9.85, 9.71, 9.34, 9.65]
# # Citeseer_t3 = map_to_span(Citeseer_t3, 6.30, 7.0, 5.1, 5.60)
# # Citeseer_st03 = map_to_span(Citeseer_st03, 7.10, 8.0, 5.1, 5.60)
# # Citeseer_st1 = map_to_span(Citeseer_st1, 9.2, 10.1, 5.1, 5.60)
#
# x = [0, 0.33, 0.67, 1.0]
# y_t1 = [1, 1, 1, 1]
# y_t3 = [2, 2, 2, 2]
# y_st03 = [3, 3, 3, 3]
# y_st1 = [4, 4, 4, 4]
# Citeseer_t1 = [5.13, 5.12, 5.14, 5.23]
# Citeseer_t3 = [6.42, 6.39, 6.40, 6.54]
# Citeseer_st03 = [7.21, 7.19, 7.20, 7.25]
# Citeseer_st1 = [9.34, 9.26, 9.54, 9.57]
# Citeseer_t3 = map_to_span(Citeseer_t3, 6.35, 6.6, 5.1, 5.30)
# Citeseer_st03 = map_to_span(Citeseer_st03, 7.15, 7.3, 5.1, 5.30)
# Citeseer_st1 = map_to_span(Citeseer_st1, 9.2, 9.6, 5.1, 5.30)
#
# fig = plt.figure(figsize=(5, 5))
# ax = fig.add_subplot(111, projection='3d')
# ax.xaxis.pane.fill = True
# #ax.xaxis.pane.set_facecolor('#d4d4d4')
# ax.yaxis.pane.fill = True
# #ax.yaxis.pane.set_facecolor('#d4d4d4')
# ax.zaxis.pane.fill = True
# ax.zaxis.pane.set_facecolor('#d4d4d4')
#
# plot_filled_line(x, y_t1, Citeseer_t1, '#2e7ebb', 'Block-T\n1%')
# plot_filled_line(x, y_t3, Citeseer_t3, '#4c9390', 'Block-T\n3%')
# plot_filled_line(x, y_st03, Citeseer_st03, '#d65d48', 'Block-ST\n0.3%')
# plot_filled_line(x, y_st1, Citeseer_st1, '#f6aa54', 'Block-ST\n1%')
# # ax.plot3D([0.1,0.1,0.1,0.1], [4,3,2,1], [69.341, 64.285, 45.007, 44.336], marker='s', linestyle='--',color='black', markersize=8, zorder=15)
# # z_values = [69.341, 64.285, 45.007, 44.336]
# # for i, z in enumerate(z_values):
# #     ax.text(0.1, 4-i, z + 3, f'{z:.2f}', color='black', fontsize=15, ha='center')  # 调整 z+1 来避免文字重叠在点上
#
# ax.set_xticks([0, 0.33, 0.67, 1.0])
# ax.set_xticklabels(["1", "2", "3", "5"], fontsize=15)
# ax.set_yticks([1, 2, 3, 4])
# ax.set_yticklabels(["Block-T\n1%", "Block-T\n3%", "Block-ST\n0.3%", "Block-T\n1%"], fontsize=10)
# ax.set_ylim(0.7, 4.3)   # 或 (0.5, 4.5)，自己微调
#
#
# ax.set_zticks([15, 16, 17, 18, 19])
# ax.set_zticklabels(["15", "16", "17", "18", "19"], fontsize=15)
# ax.grid(False)
# ax.set_xlabel(r'SMoE Expert Num', fontsize=15)
# # zA_min, zA_max = 15.65, 15.9
# zA_min, zA_max = 5.0, 5.40
# ax.set_zlim(zA_min, zA_max)
# # ax.set_zlim(15.65,15.90)
#
# # base_z = 15.0  # 比你的最小值略小即可，比如 15 或 14.5
# #
# # plot_filled_line(x, y_t1,   Citeseer_t1,   '#2e7ebb', base_z)
# # plot_filled_line(x, y_t3,   Citeseer_t3,   '#4c9390', base_z)
# # plot_filled_line(x, y_st03, Citeseer_st03, '#d65d48', base_z)
# # plot_filled_line(x, y_st1,  Citeseer_st1,  '#f6aa54', base_z)
# #
# # ax.set_xticks([2,3,4,6,10])
# # ax.set_xticklabels(["2","3","4","6","10"], fontsize=15)
# #
# # ax.set_zlim(15, 19)
# # ax.set_zticks([15,16,17,18,19])
#
# # zB_real_min, zB_real_max = 0.1, 0.5
# # zB_real = [0.12, 0.18, 0.21, 0.35, 0.44]   # 例子
# # zB_plot = map_to_span(zB_real, zB_real_min, zB_real_max, zA_min, zA_max)
# # print(zB_plot)
# # x_axis2 = 1 + 0.6
# # y_axis2 = 4 + 0.2
# #
# # draw_fake_zaxis(
# #     ax,
# #     x=x_axis2, y=y_axis2,
# #     z_plot_min=zA_min, z_plot_max=zA_max,
# #     tick_values_real=[0.1, 0.2, 0.3, 0.4, 0.5],
# #     real_min=zB_real_min, real_max=zB_real_max,
# #     label="Metric (Group B)"
# # )
#
# plt.subplots_adjust(left=0.05, right=0.9, top=0.95, bottom=0.05)
# # plt.savefig("./figure/hyper_SLL_Citeseer.pdf", bbox_inches='tight')
# # plt.savefig("./figure/hyper_SLL_Citeseer.png", bbox_inches='tight')
# plt.show()
# # fig.savefig('/home/wangyiming/fig/Hyper-nyclol.pdf', bbox_inches='tight')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

def plot_gpu_memory(param, block, block_st):
    assert len(param) == len(block) == len(block_st)

    x = np.arange(len(param))
    width = 0.36

    base_color_a = "#E1BD83"
    base_color_b = "#CB8D8D"
    hi_color_a   = "#E1BD83"
    hi_color_b   = "#CB8D8D"

    colors_a = [base_color_a] * len(param)
    colors_b = [base_color_b] * len(param)
    colors_a[-1] = hi_color_a
    colors_b[-1] = hi_color_b

    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    ax2 = ax.twinx()  # ✅ 右侧 y 轴

    # 左轴画 block
    bars_a = ax.bar(x - width/2, block, width, label="Block", color=colors_a)
    # 右轴画 block_st
    bars_b = ax2.bar(x + width/2, block_st, width, label="Block_ST", color=colors_b)

    # ax.set_title("GPU Memory")
    # ax.set_xlabel(r"$\lambda$ in $\mathcal{L}_{conf}$", fontsize=12, fontweight='bold')
    # ax.set_xlabel("SMoE Expert Num", fontsize=20, fontweight='bold')
    ax.set_xlabel("Lambda in Auxiliary Loss", fontsize=20, fontweight='bold')
    ax.set_ylabel("MAE-Block-T", fontsize=20, fontweight='bold')        # 左轴标签
    ax2.set_ylabel("MAE-Block-ST", fontsize=20, fontweight='bold')    # 右轴标签

    # x轴标签
    ax.set_xticks(x)
    ax.set_xticklabels(param, rotation=0)

    # 网格（用左轴的就行）
    ax.grid(axis="y", alpha=0.25)

    # ✅ y轴刻度格式：不保留 1 位小数（这里用 2 位，你也可以改成 '%.0f'）
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

    # ✅ 各自设置 y 轴范围（分别根据自身数据拉伸）
    def set_ylim_tight(axis, data, pad_ratio=0.2, min_pad=0.02, top_extra_ratio=0.25):
        dmin, dmax = float(min(data)), float(max(data))
        dr = max(dmax - dmin, 1e-9)

        pad = max(min_pad, dr * pad_ratio)
        # 上边额外留白（让最大值更“高一点”更美观）
        top_extra = max(min_pad, dr * top_extra_ratio)

        axis.set_ylim(dmin - pad, dmax + pad + top_extra)

    set_ylim_tight(ax, block)
    set_ylim_tight(ax2, block_st)

    # 柱顶数字（不保留 1 位小数 -> 改成 2 位小数）
    def label_bars(bar_container, axis, fmt="{:.2f}"):
        for b in bar_container:
            h = b.get_height()
            axis.annotate(
                fmt.format(h),
                xy=(b.get_x() + b.get_width()/2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=70,
                fontsize=13
            )

    label_bars(bars_a, ax, fmt="{:.2f}")
    label_bars(bars_b, ax2, fmt="{:.2f}")

    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", labelsize=14)
    ax2.tick_params(axis="y", labelsize=14)

    # 合并图例（左右轴各一份 legend handle）
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=14)

    # scale_top = 1.28
    # y0, y1 = ax.get_ylim()
    # ax.set_ylim(y0, y0 + (y1 - y0) * scale_top)
    # y0, y1 = ax2.get_ylim()
    # ax2.set_ylim(y0, y0 + (y1 - y0) * scale_top)

    plt.tight_layout()
    # plt.show()
    fig.savefig('/home/wangyiming/fig/Hyper-AirL.pdf', bbox_inches='tight')



if __name__ == "__main__":
    # ====== 替换数据的位置 ======
    # param = ["2", "3", "4", "6", "10"]
    param = ["1", "2", "3", "5"]
    # block = [5.37, 5.13, 5.25, 5.24, 5.54]
    # block_st = [7.47, 7.27, 7.19, 7.51, 7.85]
    # block = [15.80, 15.73, 15.70, 15.78, 15.82]
    # block_st = [16.97, 16.94, 16.86, 16.81, 16.88]
    block = [15.80, 15.77, 15.70, 15.88]
    block_st = [16.86, 16.84, 16.81, 16.93]
    # block = [5.13, 5.12, 5.14, 5.23]
    # block_st = [7.21, 7.19, 7.20, 7.25]
    # ==========================

    plot_gpu_memory(param, block, block_st)


