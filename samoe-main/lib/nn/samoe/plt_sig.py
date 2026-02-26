import numpy as np
from lib.nn.samoe.samoe_model_v0 import loadGraph, PartitionTree
import matplotlib.pyplot as plt
# import numpy as np
#     import matplotlib.pyplot as plt

def plt_sig_block(y_global, sig, adj_path="./metr-la/."):
    _, cluster = y_global.subnodes()

    scatter = plt.scatter(sig[:, 0],
                          sig[:, 1],
                          c=cluster,
                          cmap='tab20',
                          edgecolors='white',
                          s=60
                          )

    name = adj_path.split('/')[-2]

    # 3. 绘制散点图
    # plt.scatter(x, y, color='blue', alpha=0.6, label=name)

    # 4. 设置图表属性
    # plt.xlabel('X 轴')
    # plt.ylabel('Y 轴')
    # plt.title('100个点的散点图')
    # plt.legend()
    handles, labels = scatter.legend_elements()
    plt.legend(handles, labels, title=name, loc="best", ncol=2)
    # plt.grid(True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    return


def plt_sig_xy(adj_path: str):
    # adj = loadGraph(adj_path)
    # nn_adj = np.zeros((adj.shape[0], adj.shape[0]))
    # rows = np.repeat(np.arange(adj.shape[0]), adj.shape[1])
    # cols = adj.flatten()
    # nn_adj[rows, cols] = 1
    nn_adj = np.load(adj_path)
    nn_adj = np.maximum(nn_adj, nn_adj.transpose(1, 0))
    nid_list = range(nn_adj.shape[0])
    nn_adj[nid_list, nid_list] = 0
    if np.sum(nn_adj, axis=-1).min() == 0:
        zero_pos = np.where(np.sum(nn_adj, axis=-1) == 0)[0]
        nn_adj[zero_pos, zero_pos] = 1
    # nn_adj = nn_adj + np.eye(nn_adj.shape[0])
    y_global = PartitionTree(adj_matrix=nn_adj)
    y_global.build_encoding_tree(k=2)

    # sig = np.concatenate([y_global.calulate_significancev0(cluster_norm=False)[:, None],
    #                       y_global.calulate_significancev0_cluster(cluster_norm=False)[:, None],
    #                       y_global.calulate_significance(cluster_norm=False)], axis=1)

    sig = np.concatenate([y_global.calulate_significancev0()[:, None],
                          y_global.calulate_significancev0_cluster()[:, None],
                          y_global.calulate_significance_1d(cluster_norm=False)[:, None],
                          y_global.calulate_significance(),
                          np.ones((nn_adj.shape[0], 1))], axis=1)

    _, cluster = y_global.subnodes()

    scatter = plt.scatter(sig[:, 0],
                          sig[:, 1],
                          c=cluster,
                          cmap='tab20',
                          edgecolors='white',
                          s=60
                          )

    name = adj_path.split('/')[-2]

    # 3. 绘制散点图
    # plt.scatter(x, y, color='blue', alpha=0.6, label=name)

    # 4. 设置图表属性
    # plt.xlabel('X 轴')
    # plt.ylabel('Y 轴')
    # plt.title('100个点的散点图')
    # plt.legend()
    handles, labels = scatter.legend_elements()
    plt.legend(handles, labels, title=name, loc="best", ncol=2)
    # plt.grid(True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    return


def plt_sig(adj_path: str):
    # nn_adj = np.load(adj_path)
    adj = loadGraph(adj_path)
    nn_adj = np.zeros((adj.shape[0], adj.shape[0]))
    rows = np.repeat(np.arange(adj.shape[0]), adj.shape[1])
    cols = adj.flatten()
    nn_adj[rows, cols] = 1
    nn_adj = np.maximum(nn_adj, nn_adj.transpose(1, 0))
    nid_list = range(nn_adj.shape[0])
    nn_adj[nid_list, nid_list] = 0
    if np.sum(nn_adj, axis=-1).min() == 0:
        zero_pos = np.where(np.sum(nn_adj, axis=-1) == 0)[0]
        nn_adj[zero_pos, zero_pos] = 1
    # nn_adj = nn_adj + np.eye(nn_adj.shape[0])
    y_global = PartitionTree(adj_matrix=nn_adj)
    y_global.build_encoding_tree(k=2)
    n_points = y_global.g_num_nodes

    try:
        sig = np.load(f"/home/wangyiming/MModel/NewMoE/data/{adj_path.split('/')[-2]}/sig1.npy")
    except:
        sig = np.concatenate([y_global.calulate_significancev0()[:, None],
                              # y_global.calulate_significancev0_cluster()[:, None],
                              y_global.calulate_significance_1d(cluster_norm=False)[:, None],
                              y_global.calulate_significance()[:, :1],
                              ], axis=1)

    n_clusters, clusters = y_global.subnodes()

    # A. 自动选择色板
    if n_clusters <= 10:
        cmap_name = 'tab10'
    elif n_clusters <= 20:
        cmap_name = 'tab20'  # 扩展版，支持20种颜色
    else:
        cmap_name = 'nipy_spectral'  # 超过20种，使用高区分度光谱色

    # cmap_name = plt.get_cmap('BrBG')
    # cmap_name = plt.get_cmap('viridis')
    # cmap_name = plt.get_cmap('YlGnBu')
    # cmap_name = plt.get_cmap('magma')
    # cmap_name = plt.get_cmap('nipy_spectral')
    cmap_name = plt.get_cmap('autumn')

    x = sig[:, 0]
    y = sig[:, 2]
    scores = -sig[:, 1]
    max_pixel = 1000
    min_pixel = 100

    score_min = scores.min()
    score_max = scores.max()

    if score_max == score_min:
        sizes = np.full(n_points, (max_pixel + min_pixel) / 2)
    else:
        normalized_scores = (scores - score_min) / (score_max - score_min)
        sizes = normalized_scores * (max_pixel - min_pixel) + min_pixel

    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)  # 画布宽一点，给图例留位置

    scatter = ax.scatter(x, y,
                         s=sizes,
                         c=clusters,
                         cmap=cmap_name,
                         alpha=0.55,
                         edgecolors='face',
                         linewidth=1.5)

    legend_cols = 2
    legend1 = ax.legend(*scatter.legend_elements(num=None),
                        loc="best",
                        title="Cluster ID",
                        fontsize=18,  # 条目字体大小 (默认约10)
                        title_fontsize=22,  # 标题字体大小
                        # bbox_to_anchor=(1.02, 1),  # 移到图表右侧
                        ncol=legend_cols,
                        frameon=False
                        )  # 启用多列模式
    ax.add_artist(legend1)

    # --- B. 分数图例 ---
    def pixel_to_score(pixel_size):
        norm = (pixel_size - min_pixel) / (max_pixel - min_pixel)
        return norm * (scores.max() - scores.min()) + scores.min()

    target_scores = np.linspace(scores.min(), scores.max(), 3)
    target_sizes = (target_scores - scores.min()) / (scores.max() - scores.min()) * (max_pixel - min_pixel) + min_pixel

    kw = dict(prop="sizes",
              # num=target_sizes.tolist(),  # <--- 关键修改：只显示 3 个气泡 (Min, Mid, Max)
              color="gray",
              num=3,
              fmt="{x:.0f}",
              func=pixel_to_score)
    #
    legend2 = ax.legend(*scatter.legend_elements(**kw),
                        loc="lower right",
                        title="Shannon\n    TIE",
                        # bbox_to_anchor=(1.15, 0),
                        labelspacing=0.8,  # 气泡少的时候，增加间距更好看
                        fontsize=18,
                        title_fontsize=28,
                        frameon=False  # 可选：去掉图例边框，让画面更简洁
                        )
    legend2.get_title().set_fontweight('bold')

    ax.set_xlabel(r"Isolation TIE / $\Delta H_t$", fontsize=32, fontweight='bold')
    ax.set_ylabel(r"Separation TIE / $\Delta H_t$", fontsize=32, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.margins(0.05)
    ax.tick_params(axis='both', which='major', labelsize=20)
    scale_top = 1.2
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y0 + (y1 - y0) * scale_top)
    # ax.set_ylim(y1 - (y1 - y0) * scale_top, y1)
    ax.tick_params(axis="x", labelsize=20)
    ax.tick_params(axis="y", labelsize=20)

    # plt.subplots_adjust(right=0.8)

    data_name = adj_path.split('/')[-2]
    # plt.show()
    plt.savefig(f'/home/wangyiming/fig/bubble_plot_{data_name}.pdf', format='pdf', bbox_inches='tight')

    pass

if __name__ == '__main__':
    # plt_test()
    plt_sig('/home/wangyiming/MModel/NewMoE/data/PEMS08/adj.npy')
