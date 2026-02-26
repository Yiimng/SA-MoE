from argparse import Namespace
from einops import repeat
from tsl.nn.models import GraphWaveNetModel
import torch
from torch.nn import functional as F
import torch.nn as nn
from torch import Tensor
from typing import Optional
from einops import rearrange
import numpy as np

from lib.nn.samoe.encoding_tree import PartitionTree
from lib.nn.samoe.samoe_model import loadGraph, SignificanceEncoder
from tsl.nn.layers import NodeEmbedding
from lib.nn.samoe.torch_tree import FastStructuralEntropy


class gwn_Block(GraphWaveNetModel):
    def __init__(self, args, exog_size=0, ff_size=256, tree=None, sig=None):
        super(gwn_Block, self).__init__(args.input_dim,
                                        args.input_dim,
                                        args.output_dim,
                                        hidden_size=args.hidden_size,
                                        ff_size=ff_size,
                                        n_nodes=args.num_nodes,
                                        exog_size=exog_size,
                                        )
        self._temp_skip_out = None  # temp_forward 累积的 skip (out)
        self.ff_size = ff_size
        # self.spat_skip = nn.Linear(args.hidden_size, ff_size)
        if tree is not None:
            self.node_embeddings = NodeEmbedding(args.num_nodes, args.hidden_size // 2)
            self.sig_embeddings = SignificanceEncoder(tree, args, sig=sig)
            self.sig_encoder = nn.Linear(args.hidden_size // 2 + args.se_dim, args.hidden_size)
        else:
            self.register_parameter("sig_embeddings", None)
            self.register_parameter("sig_encoder", None)

    def st_forward(self,
                   x,
                   edge_index,
                   edge_weight,
                   u
                   ):
        if u is not None:
            if u.dim() == 3:
                u = repeat(u, 'b t f -> b t n f', n=x.size(-2))
            x = torch.cat([x, u], -1)

        if self.receptive_field > x.size(1):
            # pad temporal dimension
            x = F.pad(x, (0, 0, 0, 0, self.receptive_field - x.size(1), 0))

        if len(self.dense_sconvs):
            adj_z = self.get_learned_adj()

        x = self.input_encoder(x)
        if self.sig_embeddings is not None:
            sig_emb = self.sig_embeddings(device=x.device)
            sig_emb = sig_emb.unsqueeze(0).unsqueeze(1)
            emb = self.node_embeddings().unsqueeze(0).unsqueeze(1)
            emb = torch.cat([emb, sig_emb], -1)
            emb = self.sig_encoder(emb)
            x = x + emb
        else:
            emb = None

        out = torch.zeros(1, x.size(1), 1, 1, device=x.device)
        for i, (tconv, sconv, skip_conn, norm) in enumerate(
                zip(self.tconvs, self.sconvs, self.skip_connections,
                    self.norms)):
            res = x
            # temporal conv
            x = tconv(x)
            # residual connection -> out
            out = skip_conn(x) + out[:, -x.size(1):]
            # spatial conv
            xs = sconv(x, edge_index, edge_weight)
            if len(self.dense_sconvs):
                outs = xs + self.dense_sconvs[i](x, adj_z)
            else:
                outs = xs
            x = self.dropout(outs)
            # residual connection -> next layer
            x = x + res[:, -x.size(1):]
            x = norm(x)
        # spat_out = self.spat_skip(x)
        self._temp_skip_out = out
        return out, outs, emb

    def rdt_forward(self, out: Tensor = None):

        if out is None:
            if self._temp_skip_out is None:
                raise RuntimeError(
                    "rdt_forward 需要 out 特征，"
                    "请先调用 temp_forward，或者显式传入 out。"
                )
            out = self._temp_skip_out

        y = self.readout(out)
        return y


class SAMOE_G(nn.Module):
    def __init__(self, args: Namespace, exog_size=0, mask_size=0, tree: PartitionTree = None):
        super(SAMOE_G, self).__init__()
        sig = None
        self.temp_enum, self.spat_enum = 1, 1
        if args.use_impt or args.use_smoe:
            if tree is None:
                tree, adj = self._build_tree(args)
                if args.num_nodes == 1081:
                    sig = np.load("/home/wangyiming/MModel/NewMoE/data/PvUS/sig.npy")
                    sig = sig.transpose(1, 0)
                    if args.sig_dim == 3:
                        sig = [sig[0], sig[1], sig[2]]
                    else:
                        sig = [sig[0], sig[1]]
                self.temp_enum, self.temp_am = tree.subnodes()
                # self.spat_enum, self.spat_am = self.temp_enum, self.temp_am
                self.spat_am, sig = self._cal_node_sig(tree, args.spat_enum, sig, args.cluster_norm)
                self.spat_enum = args.spat_enum

                self.temp_am = torch.tensor(self.temp_am).int().to(args.device)
                self.spat_am = torch.tensor(self.spat_am).int().to(args.device)

                if not args.use_impt:
                    tree = None
                else:
                    self.th_tree = FastStructuralEntropy(tree, adj)

        self.args = args
        self.model = gwn_Block(args, exog_size=exog_size, tree=tree, sig=sig)
        if args.use_dmoe:
            self.router_conv = nn.Conv2d(in_channels=args.oe_dim,
                                         out_channels=args.hidden_size,
                                         kernel_size=(args.num_series, 1),
                                         stride=(1, 1),
                                         padding=(0, 0))
            self.router = nn.Linear(args.hidden_size, 2)

        if args.use_adp_smoe and args.use_smoe:
            self.sparse_router = nn.Linear(args.hidden_size, args.uas_enum)
            if args.use_sig:
                self.sparse_router = nn.Linear(args.hidden_size // 2 + 2, args.uas_enum)
            self.spat_enum, self.temp_enum = args.uas_enum, args.uas_enum

        # self.router = nn.Linear(args.oe_dim, 2)

        # self.temp_ffn = nn.Linear(args.hidden_size, args.hidden_size)
        # self.spat_ffn = nn.Linear(args.hidden_size, args.hidden_size)
        # self.temp_experts = nn.ModuleList([
        #     nn.Linear(args.hidden_size, args.hidden_size)
        # ])
        # self.spat_experts = nn.ModuleList([
        #     nn.Linear(args.hidden_size, args.hidden_size)
        # ])
        if args.use_ffn:
                self.temp_ffn = nn.Linear(self.model.ff_size, self.model.ff_size)
                self.spat_ffn = nn.Linear(args.hidden_size, self.model.ff_size)
        if args.use_smoe:
            self.temp_experts = nn.ModuleList([
                nn.Linear(self.model.ff_size, self.model.ff_size)
                for _ in range(self.temp_enum)
            ])
            self.spat_experts = nn.ModuleList([
                nn.Linear(args.hidden_size, self.model.ff_size)
                for _ in range(self.spat_enum)
            ])

    def forward(self,
                x: Tensor,
                edge_index: Tensor,
                edge_weight: Optional[Tensor] = None,
                input_mask: Optional[Tensor] = None,
                u: Optional[Tensor] = None):
        B, T, N, _ = x.shape

        if input_mask is not None:
            masked_x = x
        else:
            masked_x = x

        if hasattr(self, 'router') and hasattr(self, 'router_conv'):
            mt, ms = self._get_mask_embed(input_mask.int()[:, :, :, 0])
            oe_feature = self._construct_map(masked_x, mt, ms, input_mask.int())

            oe_input = torch.cat(oe_feature, dim=-1).permute(0, 3, 1, 2)
            oe_conv_res = self.router_conv(oe_input).squeeze(-2).transpose(1, 2)
            oe_logits = self.router(oe_conv_res)
            oe_weights = torch.softmax(oe_logits, dim=-1)
        elif hasattr(self, 'router'):
            mt, ms = self._get_mask_embed(input_mask.int()[:, :, :, 0])
            oe_feature = self._construct_map_batch(masked_x, mt, ms)
            oe_input = torch.cat(oe_feature, dim=-1)
            oe_logits = self.router(oe_input)
            oe_weights = torch.softmax(oe_logits, dim=-1)
        else:
            oe_logits = None


        out_time, out_space, emb = self.model.st_forward(masked_x, edge_index, edge_weight, u)

        if hasattr(self, "sparse_router"):
            smoe_probs = torch.softmax(self.sparse_router(emb[0, 0, :, :]), dim=-1)
            # am = smoe_probs.argmax(dim=-1)
            # smoe_probs, smoe_topk_probs = None, None

            smoe_topk_probs, am = torch.topk(smoe_probs, k=1, dim=-1)
            smoe_topk_probs = smoe_topk_probs.unsqueeze(0).unsqueeze(1)
            am = am.squeeze(-1)

            self.spat_am, self.temp_am = am, am
        else:
            smoe_probs = None

        if hasattr(self, 'temp_am') and hasattr(self, 'temp_experts'):
            out_time = self._ffn_route(out_time, self.temp_experts, self.temp_am)
            if hasattr(self, "sparse_router") and smoe_topk_probs is not None:
                out_time = out_time * smoe_topk_probs
        elif hasattr(self, 'temp_ffn'):
            out_time = self.temp_ffn(out_time)
        if hasattr(self, 'spat_am') and hasattr(self, 'spat_experts'):
            out_space = self._ffn_route(out_space, self.spat_experts, self.spat_am)
            if hasattr(self, "sparse_router") and smoe_topk_probs is not None:
                out_space = out_space * smoe_topk_probs
        elif hasattr(self, 'spat_ffn'):
            out_space = self.spat_ffn(out_space)

        if hasattr(self, 'router'):
            if oe_weights.dim() == 2:
                oe_weights = oe_weights.unsqueeze(1).unsqueeze(2).expand(B, out_space.shape[1], N, 2)
            elif oe_weights.dim() == 3:
                oe_weights = oe_weights.unsqueeze(1).expand(B, out_space.shape[1], N, 2)
            rdt_input = torch.stack((out_time, out_space), dim=-2)
            rdt_input = (oe_weights.unsqueeze(-1) * rdt_input).sum(dim=-2)
        else:
            rdt_input = out_time

        if not self.args.use_smoe_loss:
            smoe_probs = None
        return [self.model.rdt_forward(rdt_input), smoe_probs, oe_logits]

    def _cal_node_sig(self, tree: PartitionTree, enum: int, sig=None, cluster_norm=True):
        assign_m = np.zeros(tree.g_num_nodes)
        if sig is None:
            sig = [
                tree.calulate_significancev0(cluster_norm=cluster_norm),
                # tree.calulate_significancev0_cluster(cluster_norm=cluster_norm),
                tree.calulate_significance_1d(cluster_norm=False),
                tree.calulate_significance(cluster_norm=cluster_norm)[:, 0],
            ]
        # for n in range(tree.g_num_nodes):
        #     if sig[0][n] >= 0 and sig[1][n] >= 0:
        #         assign_m[n] = 0
        #     elif sig[0][n] < 0 and sig[1][n] >= 0:
        #         assign_m[n] = 1
        #     elif sig[0][n] < 0 and sig[1][n] < 0:
        #         assign_m[n] = 2
        #     elif sig[0][n] >= 0 and sig[1][n] < 0:
        #         assign_m[n] = 3

        return assign_m, sig

    def _ffn_route(self, x, experts, am):
        B, T, N, _ = x.shape
        D = experts[0].out_features
        y = torch.empty(B, T, N, D, device=x.device, dtype=x.dtype)
        for net_id, net in enumerate(experts):
            idx = (am == net_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y[:, :, idx, :] = net(x[:, :, idx, :])

        return y

    def _build_tree(self, args):
        adj = loadGraph(args.adj_path)
        nn_adj = np.zeros((args.num_nodes, args.num_nodes))
        rows = np.repeat(np.arange(args.num_nodes), adj.shape[1])
        cols = adj.flatten()
        nn_adj[rows, cols] = 1
        nn_adj = np.maximum(nn_adj, nn_adj.transpose(1, 0))
        nid_list = range(args.num_nodes)
        nn_adj[nid_list, nid_list] = 0
        if np.sum(nn_adj, axis=-1).min() == 0:
            zero_pos = np.where(np.sum(nn_adj, axis=-1) == 0)[0]
            nn_adj[zero_pos, zero_pos] = 1
        # nn_adj = nn_adj + np.eye(adj.shape[0])
        # nn_adj = np.load(args.adj_path, allow_pickle=True)
        # nn_adj = np.maximum(nn_adj, nn_adj.transpose(1, 0))
        # if nn_adj[0, 0] != 1:
        #     nn_adj = nn_adj + np.eye(nn_adj.shape[0])
        y_global = PartitionTree(adj_matrix=nn_adj)
        y_global.build_encoding_tree(k=args.ET_H)
        return y_global, nn_adj

    def _get_mask_embed(sellf, x, zero_nor=0.0):
        b, t, n = x.shape
        mt = (x != zero_nor).sum(dim=-1) / x.size(-1)
        ms = (x.transpose(-1, -2) != zero_nor).sum(dim=-1) / x.size(-2)
        mt = mt.unsqueeze(-1).expand(b, t, n).unsqueeze(-1)
        ms = ms.unsqueeze(-2).expand(b, t, n).unsqueeze(-1)

        return mt, ms

    def _construct_map_batch(self, x, mt, ms):
        B, T, N, _ = x.shape
        global_nonzero_ratio = mt[:, :, 0, 0].mean(dim=1)
        max_featrue = torch.max(torch.abs(mt - ms).reshape(B, -1), dim=-1)[0]
        std_feature = torch.std(torch.abs(mt - ms).reshape(B, -1), dim=-1)
        mean_feature = torch.mean(torch.abs(mt - ms).reshape(B, -1), dim=-1)
        min_feature = torch.median(torch.abs(mt - ms).reshape(B, -1), dim=-1)[0]
        ms_std = torch.std(ms[:, 0, :, 0], dim=-1)
        mt_std = torch.std(mt[:, :, 0, 0], dim=-1)

        oe_feature = [global_nonzero_ratio.unsqueeze(-1),
                      max_featrue.unsqueeze(-1),
                      std_feature.unsqueeze(-1),
                      mean_feature.unsqueeze(-1),
                      min_feature.unsqueeze(-1),
                      ms_std.unsqueeze(-1),
                      mt_std.unsqueeze(-1)]
        return oe_feature

    def _construct_map(self, x, mt, ms, m):
        """
        基于时空稀疏特征，为每个 batch 生成一个置信度等级，并输出相关统计特征。

        Args:
            x:  (B, T, N, C) 输入特征，只用来拿 device / dtype，不参与特征计算
            mt: (B, T, N, 1) time-wise mask embedding, 来自 get_mask_embed
            ms: (B, T, N, 1) space-wise mask embedding, 来自 get_mask_embed
            low_th:  判定“整体观测率很低”的阈值（0~1）
            high_th: 判定“整体观测率很高”的阈值（0~1）

        Returns:
            level:      (B, 1) long，{0,1,2}，分别表示 [低, 中, 高] 置信度
            oe_feature: list[Tensor]，包含若干 batch-level 特征：
                        [global_nonzero_ratio,
                         mean_diff, std_diff,
                         mt_std, ms_std]
        """
        B, T, N, D = x.shape
        mt_raw = mt[:, :, 0, 0]
        ms_raw = ms[:, 0, :, 0]

        global_nonzero_ratio = mt_raw.mean(dim=1)
        diff = mt - ms
        mt_std = mt_raw.std(dim=-1)
        ms_std = ms_raw.std(dim=-1)  # (B,)

        oe_feature = [
            mt, ms, diff, m,
            global_nonzero_ratio.view(B, 1, 1, 1).expand(B, T, N, D),  # 整体观测率（越大越好）
            mt_std.view(B, 1, 1, 1).expand(B, T, N, D),  # 时间维观测不均匀性
            ms_std.view(B, 1, 1, 1).expand(B, T, N, D),  # 空间维观测不均匀性
        ]

        return oe_feature









