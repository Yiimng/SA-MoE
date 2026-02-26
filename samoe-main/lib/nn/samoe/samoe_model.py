import torch.nn as nn
import torch
from argparse import Namespace
import torch.nn.functional as F

from torch.cuda import device

from lib.nn.samoe.encoding_tree import PartitionTree
from lib.nn.samoe.samoe_model_v0 import S2Encoder, loadGraph, SignificanceEncoder
from lib.nn.samoe.torch_tree import FastStructuralEntropy
from torch import Tensor
from typing import Optional
from einops import rearrange
import numpy as np
from lib.nn.models.hdtts_model import HDTTSModel
from tsl.nn import get_functional_activation
from tsl.nn.layers import NodeEmbedding
import tsl.datasets

class Encoder_imp(nn.Module):

    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 sig,
                 exog_size: int = None,
                 mask_size: int = None,
                 n_nodes: int = None,
                 emb_size: int = None,
                 whiten_missing: bool = False,
                 activation: str = "linear",
                 args: Namespace = None,
                 tree: PartitionTree = None):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_nodes = n_nodes
        self.emb_size = emb_size or None
        self.exog_size = exog_size or None
        self.mask_size = mask_size or None
        self.use_sig = args.use_sig

        if whiten_missing:
            assert mask_size == 1
        self.whiten_missing = whiten_missing

        self.lin_x = nn.Linear(input_size, hidden_size)

        if self.emb_size is not None:
            assert n_nodes is not None
            self.embeddings = NodeEmbedding(n_nodes, emb_size)
            # if tree is not None and args is not None:
            #     self.sig_embeddings = SignificanceEncoder(tree, args, sig=sig)
            #     # self.sig_embeddings = SignificanceEncoder(tree, args, out_dim=emb_size + args.se_dim)
            #     self.lin_emb = nn.Linear(emb_size + args.se_dim, hidden_size)
            # else:
            #     self.sig_embeddings = None
            #     self.lin_emb = nn.Linear(emb_size, hidden_size)
            self.lin_emb = nn.Linear(emb_size, hidden_size)
        else:
            self.register_parameter('embeddings', None)
            self.register_parameter('lin_emb', None)


        if tree is not None and args is not None:
            self.sig_embeddings = SignificanceEncoder(tree, args, sig=sig)
            self.lin_sig = nn.Linear(args.se_dim, hidden_size)
        else:
            self.register_parameter('sig_embeddings', None)
            self.register_parameter('lin_sig', None)

        if self.mask_size is not None:
            self.lin_mask = nn.Linear(mask_size, hidden_size)
        else:
            self.register_parameter('lin_mask', None)

        if self.exog_size is not None:
            self.lin_u = nn.Linear(exog_size, hidden_size)
        else:
            self.register_parameter('lin_u', None)

        self.activation = get_functional_activation(activation)

    def compute_shape(self, source: Tensor, target: Tensor):
        src_size = list(source.size())
        for pos, size in enumerate(target.size()[:-1]):
            if src_size[pos] not in [1, size]:
                src_size.insert(pos, 1)
        return src_size

    def forward(self, x: Tensor, mask: Optional[Tensor] = None,
                u: Optional[Tensor] = None):
        # x: [batch, *, node, *, features]
        out = self.lin_x(x)
        if self.embeddings is not None:
            emb = self.embeddings()
            # if self.sig_embeddings is not None:
            #     emb = torch.cat([emb, self.sig_embeddings(device=x.device)], dim=-1)
                # emb = self.sig_embeddings(device=x.device)
            emb = emb.view(self.compute_shape(emb, out))
            emb_ = self.lin_emb(emb)
            out = out + emb_
        else:
            emb, emb_ = None, None

        if self.sig_embeddings is not None:
            sig_emb = self.sig_embeddings(device=x.device)
            sig_emb = sig_emb.view(self.compute_shape(sig_emb, out))
            sig_emb_ = self.lin_sig(sig_emb)
            if emb_ is None:
                emb_ = torch.zeros_like(sig_emb_)
            if self.use_sig:
                sig = self.sig_embeddings.sig
                sig = sig.view(self.compute_shape(sig, out))
                emb = torch.cat([emb, sig], dim=-1)
            else:
                emb = sig_emb_ + emb_
            out = out + sig_emb_
        else:
            emb = emb_

        if mask is not None:
            if mask.ndim != x.ndim:
                mask = mask.view(self.compute_shape(mask, out))
            if self.whiten_missing:
                out = out * mask  # apply zero-imputation
            out = out + self.lin_mask(mask.float())
        if u is not None:
            if u.ndim != x.ndim:
                u = u.view(self.compute_shape(u, out))
            out = out + self.lin_u(u)
        return self.activation(out), emb


class Encoder_imp_cmb(nn.Module):

    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 sig,
                 exog_size: int = None,
                 mask_size: int = None,
                 n_nodes: int = None,
                 emb_size: int = None,
                 whiten_missing: bool = False,
                 activation: str = "linear",
                 args: Namespace = None,
                 tree: PartitionTree = None):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_nodes = n_nodes
        self.emb_size = emb_size or None
        self.exog_size = exog_size or None
        self.mask_size = mask_size or None
        self.use_sig = args.use_sig

        if whiten_missing:
            assert mask_size == 1
        self.whiten_missing = whiten_missing

        self.lin_x = nn.Linear(input_size, hidden_size)

        if self.emb_size is not None:
            assert n_nodes is not None
            self.embeddings = NodeEmbedding(n_nodes, emb_size)
            if tree is not None and args is not None:
                self.sig_embeddings = SignificanceEncoder(tree, args, sig=sig)
                # self.sig_embeddings = SignificanceEncoder(tree, args, out_dim=emb_size + args.se_dim)
                self.lin_emb = nn.Linear(emb_size + args.se_dim, hidden_size)
            else:
                self.register_parameter('sig_embeddings', None)
                self.lin_emb = nn.Linear(emb_size, hidden_size)
            # self.lin_emb = nn.Linear(emb_size, hidden_size)
        else:
            self.register_parameter('embeddings', None)
            self.register_parameter('sig_embeddings', None)
            self.register_parameter('lin_emb', None)

        if self.mask_size is not None:
            self.lin_mask = nn.Linear(mask_size, hidden_size)
        else:
            self.register_parameter('lin_mask', None)

        if self.exog_size is not None:
            self.lin_u = nn.Linear(exog_size, hidden_size)
        else:
            self.register_parameter('lin_u', None)

        self.activation = get_functional_activation(activation)

    def compute_shape(self, source: Tensor, target: Tensor):
        src_size = list(source.size())
        for pos, size in enumerate(target.size()[:-1]):
            if src_size[pos] not in [1, size]:
                src_size.insert(pos, 1)
        return src_size

    def forward(self, x: Tensor, mask: Optional[Tensor] = None,
                u: Optional[Tensor] = None):
        # x: [batch, *, node, *, features]
        out = self.lin_x(x)
        if self.embeddings is not None:
            emb = self.embeddings()
            if self.sig_embeddings is not None:
                emb = torch.cat([emb, self.sig_embeddings(device=x.device)], dim=-1)
            emb = emb.view(self.compute_shape(emb, out))
            emb = self.lin_emb(emb)
            out = out + emb

        if mask is not None:
            if mask.ndim != x.ndim:
                mask = mask.view(self.compute_shape(mask, out))
            if self.whiten_missing:
                out = out * mask  # apply zero-imputation
            out = out + self.lin_mask(mask.float())
        if u is not None:
            if u.ndim != x.ndim:
                u = u.view(self.compute_shape(u, out))
            out = out + self.lin_u(u)
        return self.activation(out), emb



class HDTTS_Block(HDTTSModel):
    def __init__(self, args, exog_size=0, mask_size=0, activation="elu", tree=None, sig=None):
        super(HDTTS_Block, self).__init__(args.input_dim,
                                          args.hidden_size,
                                          args.num_nodes,
                                          args.output_dim,
                                          args.rnn_layers,
                                          args.pooling_layers,
                                          exog_size=exog_size,
                                          mask_size=mask_size,
                                          dilation=args.dilation,
                                          mp_method=args.mp_method,
                                          mp_kernel_size=args.mp_kernel_size,
                                          activation=activation,
                                          fully_connected_readout=args.fully_connected_readout,
                                          dropout=args.dropout,
                                          )
        self.encoder_time = Encoder_imp(input_size=args.input_dim,
                                        hidden_size=args.hidden_size,
                                        sig=sig,
                                        exog_size=exog_size,
                                        mask_size=mask_size,
                                        emb_size=args.hidden_size // 2 if not args.fewshot_exp else None,
                                        n_nodes=args.num_nodes,
                                        activation=activation,
                                        args=args,
                                        tree=tree,
                                        whiten_missing=args.whiten_missing,
                                        # whiten_missing=True
                                        )

    def temp_forward(self,
                     x: Tensor,
                     edge_index: Tensor,
                     edge_weight: Optional[Tensor] = None,
                     input_mask: Optional[Tensor] = None,
                     u: Optional[Tensor] = None):
        x, emb = self.encoder_time(x, mask=input_mask, u=u)
        # out_time: [batch, time_layers, nodes, hidden]
        out_time = self.drnn(x)
        return out_time, emb

    def spa_forward(self,
                    x: Tensor,
                    edge_index: Tensor,
                    edge_weight: Optional[Tensor] = None,
                    input_mask: Optional[Tensor] = None,
                    u: Optional[Tensor] = None):
        out_space, pooled = self.spatial_conv(x, edge_index, edge_weight, cached=True)
        out_space = rearrange(out_space, 'b s t ... -> b (s t) ...')
        return out_space

    def rdt_forward(self, x: Tensor):
        out, states, alpha = self.readout(x)

        return out, None, alpha, None


class SAMOE(nn.Module):
    def __init__(self, args: Namespace, exog_size=0, mask_size=0, tree: PartitionTree = None):
        super(SAMOE, self).__init__()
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

                self.spat_am, sig = self._cal_node_sig(tree, args.spat_enum, sig, args.cluster_norm)
                self.spat_enum = args.spat_enum

                # self.spat_enum, self.spat_am = self.temp_enum, self.temp_am

                self.temp_am = torch.tensor(self.temp_am).int().to(args.device)
                self.spat_am = torch.tensor(self.spat_am).int().to(args.device)

                if not args.use_impt:
                    tree = None
                else:
                    self.th_tree = FastStructuralEntropy(tree, adj)

        self.args = args
        self.model = HDTTS_Block(args, exog_size=exog_size, mask_size=mask_size, tree=tree, sig=sig)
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

        # self.temp_experts = nn.ModuleList([
        #     nn.Sequential(
        #         nn.Linear(args.hidden_size, args.hidden_size * 2),
        #         nn.Linear(args.hidden_size * 2, args.hidden_size),
        #     )
        #     for _ in range(self.temp_enum)
        # ])
        # self.spat_experts = nn.ModuleList([
        #     nn.Sequential(
        #         nn.Linear(args.hidden_size, args.hidden_size * 2),
        #         nn.Linear(args.hidden_size * 2, args.hidden_size),
        #     )
        #     for _ in range(self.spat_enum)
        # ])

        # self.temp_ffn = nn.Sequential(
        #     nn.Linear(args.hidden_size, args.hidden_size * 2),
        #     nn.Linear(args.hidden_size * 2, args.hidden_size),
        # )
        # self.spat_ffn = nn.Sequential(
        #     nn.Linear(args.hidden_size, args.hidden_size * 2),
        #     nn.Linear(args.hidden_size * 2, args.hidden_size),
        # )

        if args.use_ffn:
                self.temp_ffn = nn.Linear(args.hidden_size, args.hidden_size)
                self.spat_ffn = nn.Linear(args.hidden_size, args.hidden_size)
        if args.use_smoe:
            self.temp_experts = nn.ModuleList([
                nn.Linear(args.hidden_size, args.hidden_size)
                for _ in range(self.temp_enum)
            ])
            self.spat_experts = nn.ModuleList([
                nn.Linear(args.hidden_size, args.hidden_size)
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


        out_time, emb = self.model.temp_forward(masked_x, edge_index, edge_weight, input_mask, u)
        out_space = self.model.spa_forward(out_time, edge_index, edge_weight, input_mask, u)
        if hasattr(self, "sparse_router"):
            smoe_probs = torch.softmax(self.sparse_router(emb[0, 0, :, :]), dim=-1)
            # sparse_router_in = emb[0].expand(out_time.shape[0], emb.shape[2], emb.shape[3])
            # if oe_conv_res is not None:
            #     # sparse_router_in = torch.cat([sparse_router_in, oe_conv_res], dim=-1)
            #     sparse_router_in = sparse_router_in + oe_conv_res
            if self.args.use_smoe_loss:
                smoe_topk_probs, am = torch.topk(smoe_probs, k=1, dim=-1)
                smoe_topk_probs = smoe_topk_probs.unsqueeze(0).unsqueeze(1)
                am = am.squeeze(-1)
            else:
                am = smoe_probs.argmax(dim=-1)
                smoe_topk_probs = None
            self.spat_am, self.temp_am = am, am
            # edit in 2026.01.24-09:59
            # edit in 2026.01.24-10:28
        else:
            smoe_probs = None
        if hasattr(self, 'temp_am') and hasattr(self, 'temp_experts'):
            out_time = self._ffn_route(out_time, self.temp_experts, self.temp_am)
            if hasattr(self, "sparse_router") and smoe_topk_probs is not None:
                out_time = out_time * smoe_topk_probs
        elif hasattr(self, 'temp_ffn'):
            out_time = self.temp_ffn(out_time)


        # out_space = self.model.spa_forward(out_time, edge_index, edge_weight, input_mask, u)
        if hasattr(self, 'spat_am') and hasattr(self, 'spat_experts'):
            out_space = self._ffn_route(out_space, self.spat_experts, self.spat_am)
            if hasattr(self, "sparse_router") and smoe_topk_probs is not None:
                out_space = out_space * smoe_topk_probs
        elif hasattr(self, 'spat_ffn'):
            out_space = self.spat_ffn(out_space)

        out_time = out_time.unsqueeze(-1).expand(*out_time.size(), self.args.pooling_layers + 1).transpose(-1, -3).transpose(-1, -2).transpose(1, 2)
        out_time = rearrange(out_time, 'b s t ... -> b (s t) ...')
        if hasattr(self, 'router'):
            if oe_weights.dim() == 2:
                oe_weights = oe_weights.unsqueeze(1).unsqueeze(2).expand(B, out_space.shape[1], N, 2)
            elif oe_weights.dim() == 3:
                oe_weights = oe_weights.unsqueeze(1).expand(B, out_space.shape[1], N, 2)
            rdt_input = torch.stack((out_time, out_space), dim=-2)
            rdt_input = (oe_weights.unsqueeze(-1) * rdt_input).sum(dim=-2)
        else:
            rdt_input = out_space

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
        B, T, N, D = x.shape
        y = torch.empty(B, T, N, D, device=x.device, dtype=x.dtype)
        for net_id, net in enumerate(experts):
            idx = (am == net_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y[:, :, idx, :] = net(x[:, :, idx, :])

        return y

    def _ffn_route_batch(self, x, experts, am):
        """
        x: (B, T, N, D)
        experts: List of expert networks (ModuleList)
        am: (B, N) - Assignment Matrix
        """
        B, T, N, D = x.shape
        y = torch.zeros_like(x)

        for net_id, net in enumerate(experts):
            b_idx, n_idx = (am == net_id).nonzero(as_tuple=True)
            if b_idx.numel() == 0:
                continue
            selected_x = x[b_idx, :, n_idx, :]
            processed = net(selected_x)
            y[b_idx, :, n_idx, :] = processed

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
