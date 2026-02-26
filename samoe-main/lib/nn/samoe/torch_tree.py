import torch
import torch.nn as nn
import torch.nn.functional as F


class FastStructuralEntropy(nn.Module):
    def __init__(self, partition_tree, adj, device='cuda'):
        """
        初始化时进行一次性的树结构预处理
        partition_tree: 原本的 Python 树对象
        """
        super().__init__()
        self.device = device
        self.adj_knn = adj
        self.num_nodes = partition_tree.g_num_nodes
        self.org_entropy = torch.tensor(partition_tree.entropy()).float().to(device)

        # 将树节点平铺为列表，建立索引映射
        self.tree_nodes = list(partition_tree.tree_node.values())
        self.num_tree_nodes = len(self.tree_nodes)
        self.id_map = {node.ID: i for i, node in enumerate(self.tree_nodes)}

        # --- 预计算矩阵 (注册为 buffer 以便随模型保存但不更新梯度) ---

        # 1. 隶属度矩阵 M: (Num_Tree, N)
        # M[i, j] = 1 表示树节点 i 包含了原图节点 j
        membership = torch.zeros((self.num_tree_nodes, self.num_nodes), device=device)

        # 2. 父节点索引
        parent_indices = torch.zeros(self.num_tree_nodes, dtype=torch.long, device=device)

        # 3. 有效节点 Mask (根节点不参与熵计算)
        valid_mask = torch.zeros(self.num_tree_nodes, dtype=torch.bool, device=device)

        # 4. 静态图 Mask (用于构图阶段)
        # 假设 partition_tree.adj_matrix 是 numpy array
        static_adj = torch.tensor(partition_tree.adj_matrix, dtype=torch.float32, device=device)
        self.register_buffer('static_mask', static_adj > 0)  # Boolean Mask

        for i, node in enumerate(self.tree_nodes):
            # 填充 M
            if node.partition:
                membership[i, node.partition] = 1.0

            # 填充 Parent
            if node.parent is not None:
                parent_indices[i] = self.id_map[node.parent]
                valid_mask[i] = True
            else:
                parent_indices[i] = i  # 根节点指向自己防越界

        self.register_buffer('membership_mat', membership)
        self.register_buffer('parent_indices', parent_indices)
        self.register_buffer('valid_mask', valid_mask)

        # 预计算静态图的熵 (常量)
        # 如果需要 Delta H，这里可以算好 H(Prior)
        # self.h_prior = ...

        self.dH_memory = None

    def construct_dynamic_graph(self, raw_logits):
        """
        构建动态图：Static Mask + Top2
        raw_logits: (Batch, N, N) 模型输出的原始关联分数
        """
        B, N, _ = raw_logits.shape

        # 1. 获取 Top2 的 Mask
        # dim=-1 表示对每个节点选出连接权重最大的 2 个邻居
        _, topk_indices = torch.topk(raw_logits, k=2, dim=-1)

        # 创建 Top2 Mask (B, N, N)
        topk_mask = torch.zeros_like(raw_logits, dtype=torch.bool)
        # scatter 需要 index 维度匹配，这里利用 scatter 把对应位置置 True
        topk_mask.scatter_(dim=2, index=topk_indices, value=True)

        # 2. 合并 Mask (逻辑或)
        # static_mask 会自动广播到 (B, N, N)
        final_mask = self.static_mask | topk_mask

        # 3. 应用 Mask
        # 这里假设使用 raw_logits 作为权重，也可以过一下 softmax 或 relu
        adj_dynamic = raw_logits * final_mask.float()

        # 归一化 (可选，取决于你对 Vol 的定义，通常建议归一化以稳定计算)
        # adj_dynamic = F.normalize(adj_dynamic, p=1, dim=-1)

        return adj_dynamic


    def get_G_task_torch(self, feature, m=None, k_top=2):
        """
        构造 batched 的 G_task（时间相似度 + 拓扑 knn）- PyTorch 版本

        参数
        ----
        adj_knn:
            - torch.Tensor 或 np.ndarray, 形状 [N, N]，静态拓扑矩阵
        feature:
            - torch.Tensor, 形状 [B, T, N, 1]
        m:
            - torch.Tensor, 形状 [B, T, N, 1] 或 None
        k_top:
            - int, Top-k 邻居数量

        返回
        ----
        g_task: torch.Tensor, 形状 [B, N, N]
        """
        # 确保输入是 Tensor 且在同一设备上
        device = feature.device

        if not isinstance(self.adj_knn, torch.Tensor):
            adj_knn = torch.tensor(self.adj_knn, device=device)
            self.adj_knn = torch.tensor(self.adj_knn, device=device)
        else:
            adj_knn = self.adj_knn.to(device)

        # 维度检查
        assert feature.ndim == 4
        B, T, N, C = feature.shape
        assert C == 1

        # ---------- 1) 预处理特征 & 归一化 ----------
        # [B, T, N, 1] -> [B, N, T]
        feature[feature < 0] = 0
        feat = feature[..., 0].permute(0, 2, 1).contiguous()

        # 填充 0 值防止除以 0 (虽然 F.normalize 会处理 eps，但保持逻辑一致)
        # 注意：在 torch 中通常不需要像 numpy 那样手动加 1e-8，F.normalize 自带 eps
        # 归一化: L2 norm over dim=-1 (Time axis)
        f_norm = F.normalize(feat, p=2, dim=-1, eps=1e-8)  # [B, N, T]

        # ---------- 2) 计算带 batch 的余弦相似度矩阵 ----------
        # cos_sim = X * X^T
        # [B, N, T] @ [B, T, N] -> [B, N, N]
        sim_matrix = torch.bmm(f_norm, f_norm.transpose(1, 2))
        sim_matrix = torch.clamp(sim_matrix, min=-1.0, max=1.0)

        # 处理 mask (如果存在)
        if m is not None:
            # m: [B, T, N, 1] -> [B, N, T]
            mask_t = m[..., 0].permute(0, 2, 1)
            # 找出缺失值的位置 (0 表示缺失)
            miss_mask = (mask_t == 0)

            # 复制一份用于 mask 计算
            f_mask = f_norm.clone()
            f_mask[miss_mask] = 0.0

            # 重新计算带 mask 的相似度
            sim_matrix_mask = torch.bmm(f_mask, f_mask.transpose(1, 2))
        else:
            sim_matrix_mask = sim_matrix

        # ---------- 3) prior_mask: 拓扑邻接 -> bool mask ----------
        # [N, N] -> [1, N, N] 用于广播
        prior_mask = (adj_knn > 0).bool().unsqueeze(0)

        # ---------- 4) top-k 相似度邻居 mask ----------
        # PyTorch 自带 topk，不需要像 numpy 那样 argpartition
        # values: [B, N, k], indices: [B, N, k]
        _, topk_indices = torch.topk(sim_matrix_mask, k=k_top, dim=-1)

        # 构造全 False 的 mask [B, N, N]
        topk_mask = torch.zeros_like(sim_matrix_mask, dtype=torch.bool)

        # 使用 scatter_ 将 topk 位置置为 True
        # scatter_ 需要 src 是 tensor，这里直接赋 True 即可，或者构造 ones tensor
        # dim=2 表示在最后一个维度（列）上根据索引填充
        topk_mask.scatter_(dim=2, index=topk_indices, value=True)

        # ---------- 5) 合并拓扑 & top-k ----------
        combined_mask = prior_mask | topk_mask

        # 去掉对角线 (self-loop 后面单独处理)
        # 生成对角线 mask [N, N] -> [1, N, N]
        eye_mask = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
        combined_mask = combined_mask & (~eye_mask)

        # ---------- 6) 用 mask 从 sim_matrix_mask 中抽取边权 ----------
        # 这里的 0.0 是 float 类型，保证梯度截断
        g_task = torch.where(combined_mask, sim_matrix_mask, torch.tensor(0.0, device=device))

        # ---------- 7) 确保每个节点至少有一条边（加 self-loop） ----------
        # 检查每一行是否全为 0
        row_sum = g_task.sum(dim=-1)  # [B, N]
        isolated_mask = (row_sum == 0)  # [B, N]

        # 对孤立节点添加自环
        # 方法：构造一个 batch 的对角矩阵，只加到 isolated 的行上
        # 但更简单的方法是：直接把对角线加 1.0，但只针对 isolated 的那些 batch/node
        if isolated_mask.any():
            # isolated_mask: [B, N] -> unsqueeze -> [B, N, 1]
            # eye: [N, N]
            # 我们只在 isolated_mask 为 True 的行，且是对角线的位置赋值 1.0

            # 这种写法利用广播：
            # g_task += isolated_mask.unsqueeze(-1) * torch.eye(N, device=device)
            # 上面写法的问题是它会给 sim_matrix 原本的值加上 1。
            # 原逻辑是：如果没有边，则强制设为自环 1.0。

            iso_indices = torch.where(isolated_mask)  # (batch_idx, node_idx)
            # 给这些 (b, n) 的 (n, n) 位置设为 1.0
            g_task[iso_indices[0], iso_indices[1], iso_indices[1]] = 1.0

        # ---------- 8) 对称化（无向图） ----------
        # Max symmetric
        g_task = torch.max(g_task, g_task.transpose(1, 2))

        return g_task


    def forward(self, raw_data, medium_filter=True):
        """
        输入: 模型输出的 logits (Batch, N, N)
        输出: 全局结构熵 (Batch,)
        """
        # --- 步骤 1: 快速构图 ---
        x, mask = raw_data
        adj = self.get_G_task_torch(x, mask)
        B, N, _ = adj.shape

        # --- 步骤 2: 计算 Vol (体积) ---
        # 2.1 原图节点体积 (Batch, N)
        # 假设是无向图或者关注出度，Sum(-1)
        node_vol = torch.sum(adj, dim=-1)

        # 2.2 树节点体积 (Batch, Num_Tree)
        # 矩阵乘法: (B, N) x (N, Num_Tree) -> (B, Num_Tree)
        # 利用转置的隶属度矩阵快速聚合
        tree_vol = torch.matmul(node_vol, self.membership_mat.T)

        # 2.3 根节点总体积 (Batch, 1)
        # 假设树列表中最后一个是根或者直接取 max
        # 更稳妥的是直接对 node_vol 求和
        total_vol = node_vol.sum(dim=1, keepdim=True)

        # --- 步骤 3: 计算 g (Flow/Cut) ---
        # g_i = Vol_i - Inner_Flow_i
        # Inner_Flow_i = sum(Weight_uv) for u,v in Partition_i

        # 这是一个计算瓶颈，对于 N=1000，利用矩阵 trick
        # Inner_Flow = diag( M * Adj * M.T )
        # 展开计算: (B, N, Num_Tree)
        adj_M_T = torch.matmul(adj, self.membership_mat.T)

        # 我们只需要对角线元素，不需要算出 (Num_Tree, Num_Tree) 的大矩阵
        # 对应元素相乘后求和: sum( (Adj * M.T) * M.T )
        # M.T 是 (N, Num_Tree), 扩展为 (1, N, Num_Tree)
        # adj_M_T 是 (B, N, Num_Tree)
        # 结果 inner_flow 是 (B, Num_Tree)
        inner_flow_mask = torch.cat([torch.zeros(B, N).float(), torch.ones(B, (int(self.membership_mat.size(0)) - N))], dim=-1).to(adj_M_T.device)
        inner_flow = torch.sum(adj_M_T * self.membership_mat.T.unsqueeze(0), dim=1)
        inner_flow = inner_flow_mask * inner_flow
        # 计算 g
        tree_g = tree_vol - inner_flow

        # --- 步骤 4: 计算熵 ---
        # 找到父节点的 Vol
        # gather index 需要扩展维度: (Batch, Num_Tree)
        expand_indices = self.parent_indices.unsqueeze(0).expand(B, -1)
        parent_vol = torch.gather(tree_vol, 1, expand_indices)

        # 防止 log(0)
        eps = 1e-10

        # H term: - (g / V_root) * log2(Vol / Parent_Vol)
        term1 = - (tree_g / (total_vol + eps))
        term2 = torch.log2((tree_vol + eps) / (parent_vol + eps))

        # 逐节点熵
        node_entropies = term1 * term2

        # 汇总 (只取有效节点)
        batch_H = torch.sum(node_entropies * self.valid_mask.unsqueeze(0), dim=1)

        delta_H = (batch_H - self.org_entropy.unsqueeze(0))

        if self.dH_memory is None:
            self.dH_memory = delta_H.flatten()
        else:
            self.dH_memory = torch.cat([self.dH_memory, delta_H.flatten()], dim=-1)
        if medium_filter:
            delta_H[delta_H <= torch.median(self.dH_memory)] = 0

        return delta_H

