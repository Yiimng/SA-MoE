import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def plot_filled_line(x, y, z, color, label):    
    # 创建面（连接折线与底面的投影）
    for i in range(len(x)-1):
        verts = [[(x[i], y[i], 30), 
                  (x[i], y[i], z[i]), 
                  (x[i+1], y[i+1], z[i+1]), 
                  (x[i+1], y[i+1], 30)]]# 4个顶点构成一个垂直于底面的矩形
        poly = Poly3DCollection(verts, color=color, alpha=0.6, edgecolor='none')
        ax.add_collection3d(poly)
    # 绘制折线
    ax.plot3D(x, y, z, marker='o', color=color, markersize=0)
    ax.plot3D([0.1,0.1,1.0,1.0],[y[0],y[0],y[0],y[0]], [z[0],30,30,z[-1]], marker='o' ,color=color, markersize=0)
    ax.scatter(x, y, z, color='black', edgecolors='black', marker='o', s=40, zorder=5)


x=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
y_ari=[1, 1, 1, 1, 1, 1]
y_nmi=[2, 2, 2, 2, 2, 2]
y_f1=[3, 3, 3, 3, 3, 3]
y_acc =[4, 4, 4, 4, 4, 4]
Citeseer_nmi=[44.336, 44.149, 43.919, 38.500, 38.319, 38.541]
Citeseer_ari=[45.007, 44.765, 44.518, 36.288, 36.205, 36.318]
Citeseer_acc=[69.341, 68.920, 68.800, 48.902, 51.457, 47.580]
Citeseer_f1 =[64.285, 63.940, 63.846, 41.038, 40.801, 39.159]

fig = plt.figure(figsize=(5, 5))
ax = fig.add_subplot(111, projection='3d')
ax.xaxis.pane.fill = True
#ax.xaxis.pane.set_facecolor('#d4d4d4')
ax.yaxis.pane.fill = True
#ax.yaxis.pane.set_facecolor('#d4d4d4')
ax.zaxis.pane.fill = True
ax.zaxis.pane.set_facecolor('#d4d4d4')

plot_filled_line(x, y_acc, Citeseer_acc, '#2e7ebb', 'ACC')
plot_filled_line(x, y_f1, Citeseer_f1, '#4c9390', 'F1')
plot_filled_line(x, y_nmi, Citeseer_nmi, '#d65d48', 'NMI')
plot_filled_line(x, y_ari, Citeseer_ari, '#f6aa54', 'ARI')
ax.plot3D([0.1,0.1,0.1,0.1], [4,3,2,1], [69.341, 64.285, 45.007, 44.336], marker='s', linestyle='--',color='black', markersize=8, zorder=15)
z_values = [69.341, 64.285, 45.007, 44.336]
for i, z in enumerate(z_values):
    ax.text(0.1, 4-i, z + 3, f'{z:.2f}', color='black', fontsize=15, ha='center')  # 调整 z+1 来避免文字重叠在点上

ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=15)
ax.set_yticks([1, 2, 3, 4])
ax.set_yticklabels(["ARI", "NMI", "F1", "ACC"], fontsize=15)
ax.set_ylim(0.7, 4.3)   # 或 (0.5, 4.5)，自己微调
ax.set_zticks([35, 45, 55, 65])
ax.set_zticklabels(["35", "45", "55", "65"], fontsize=15)
ax.grid(False)
ax.set_xlabel(r'$\beta_f$', fontsize=18)
ax.set_zlim(30,70)

plt.subplots_adjust(left=0.05, right=0.9, top=0.95, bottom=0.05)
# plt.savefig("./figure/hyper_SLL_Citeseer.pdf", bbox_inches='tight')
# plt.savefig("./figure/hyper_SLL_Citeseer.png", bbox_inches='tight')
plt.show()