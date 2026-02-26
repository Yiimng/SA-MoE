import matplotlib.pyplot as plt
import numpy as np

# --- 模拟数据 ---
# x_labels = ['0.3%','0.5%','0.7%','1.0%']
x_labels = ['1.0%','1.5%','2.0%','3.0%']
x = np.arange(len(x_labels))

# 各模型对应的推理误差数据 (根据原图视觉估计)
# tf = [18.33, 18.66, 19.07, 19.77]
samoe_a = [15.72, 15.91, 16.18, 16.83]
gwnet = [16.68, 16.92, 17.14, 17.67]
samoe_g = [16.45, 16.50, 16.61, 17.13]
hdtts = [15.75, 15.93, 16.15, 16.48]
samoe_hd = [15.70, 15.84, 16.10, 16.34]

# tf = [19.54]
# samoe_a = [16.98, 17.33, 17.93, 18.56]
# gwnet = [18.23, 18.64, 19.20, 19.89]
# samoe_g = [17.81, 18.24, 18.72, 19.53]
# hdtts = [16.97, 17.28, 17.90, 18.24]
# samoe_hd = [16.81, 17.10, 17.69, 18.07]

# samoe_a = [175.53, 184.37, 188.26, 206.02]
# gwnet = [221.18, 230.01, 224.86, 232.46]
# samoe_g = [224.91, 230.46, 232.84, 237.45]
# hdtts = [191.35, 207.06, 214.82, 228.67]
# samoe_hd = [179.87, 192.01, 193.07, 204.82]

# samoe_a = [195.01, 220.53, 221.59, 263.47]
# gwnet = [237.57, 255.67, 267.76, 289.49]
# samoe_g = [243.98, 264.59, 268.80, 287.32]
# hdtts = [213.81, 241.08, 253.74, 274.68]
# samoe_hd = [203.62, 220.02, 221.87, 256.97]


def plot_figure():
    # 设置绘图风格
    plt.style.use('ggplot')  # 使用 ggplot 风格来快速获得灰色背景和白色网格
    fig, ax = plt.subplots(figsize=(8, 6.5), facecolor='#f0f0f0')
    ax.set_facecolor('#f0f0f0')  # 设置绘图区背景色

    # --- 绘图参数设置 ---
    # 颜色参考原图
    colors = {
        'Transformer': '#274c5c',
        'SAMOE_A': '#d46c51',
        'GWnet': '#faac6a',
        'SAMOE_G': '#f6be2a',
        'HDTTS_AMP': '#47988f',
        'SAMOE_HD': '#7f7cb6'
    }

    # 绘制折线
    # markersize: 标记大小, alpha: 透明度, linewidth: 线宽
    # ax.plot(x, tf, marker='o', color=colors['Transformer'], label='Transformer', markersize=10, alpha=0.6, linewidth=2)
    ax.plot(x, samoe_a, marker='s', color=colors['SAMOE_A'], label='SAMOE_A', markersize=10,
            alpha=0.9, linewidth=2)
    ax.plot(x, gwnet, marker='D', color=colors['GWnet'], label='GWnet', markersize=10, alpha=0.9, linewidth=2)
    ax.plot(x, samoe_g, marker='^', color=colors['SAMOE_G'], label='SAMOE_G', markersize=10, alpha=0.9, linewidth=2)
    ax.plot(x, hdtts, marker='*', color=colors['HDTTS_AMP'], label='HDTTS_AMP', markersize=12, alpha=0.9, linewidth=3)
    ax.plot(x, samoe_hd, marker='h', color=colors['SAMOE_HD'], label='SAMOE_HD', markersize=12, linewidth=3)

    # --- 细节微调 ---
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=14, fontweight='normal')
    # plt.yticks(np.arange(160, 240, 15), fontsize=14)
    plt.yticks(np.arange(15.5, 18, 1), fontsize=14)

    # 坐标轴标签 (加粗)
    ax.set_xlabel('Block-T Missing Fault Rate', fontsize=22, fontweight='bold')
    ax.set_ylabel('Inference Error', fontsize=22, fontweight='bold')

    # 图例设置
    ax.legend(fontsize=15, loc='best', frameon=True, facecolor='white')

    # 网格线设置
    ax.grid(True, linestyle='-', linewidth=1.2, color='lightgray')

    # 去除边框（可选，根据原图视觉效果）
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    return fig


# --- 版本 1: 直接显示 ---
print("展示图表...")
plot_figure()
plt.show()

# --- 版本 2: 保存图片 ---
# 建议保存为 pdf 或高 dpi 的 png 以用于论文
# fig = plot_figure()
# fig.savefig('/home/wangyiming/fig/Robust-AirBT.pdf', bbox_inches='tight')
# print("图片已保存为 inference_error_plot.png")