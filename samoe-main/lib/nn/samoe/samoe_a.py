import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
from einops import rearrange
from argparse import Namespace
import math
import numpy as np

from lib.nn.samoe.samoe_model_v0 import loadGraph, PartitionTree
from lib.nn.samoe.samoe_model import Encoder_imp
from torch.nn.modules.transformer import _get_seq_len, _detect_is_causal_mask

def get_activation_module(activation):
    if isinstance(activation, str):
        if activation.lower() == "relu":
            return nn.ReLU()
        elif activation.lower() == "gelu":
            return nn.GELU()
        elif activation.lower() == "elu":
            return nn.ELU()
        elif activation.lower() == "leaky_relu":
            return nn.LeakyReLU()
    elif isinstance(activation, nn.Module):
        return activation
    # 默认返回 ReLU 以防万一，或者可以抛出错误
    return nn.ReLU()

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].unsqueeze(0)


class AttentionReadout(nn.Module):
    def __init__(self, input_dim, output_dim, horizon, hidden_dim=None):
        super().__init__()
        self.horizon = horizon
        self.output_dim = output_dim
        hidden_dim = hidden_dim or input_dim

        self.query = nn.Parameter(torch.empty(horizon, hidden_dim))
        nn.init.xavier_uniform_(self.query)

        self.key_proj = nn.Linear(input_dim, hidden_dim)
        self.value_proj = nn.Linear(input_dim, hidden_dim)
        self.final_proj = nn.Linear(hidden_dim, output_dim)

        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)

    def forward(self, x):
        B, T, N, D = x.shape

        x_flat = rearrange(x, 'b t n d -> (b n) t d')

        # K, V
        k = self.key_proj(x_flat)
        v = self.value_proj(x_flat)

        # Q: (Horizon, D) -> (B*N, Horizon, D)
        q = self.query.unsqueeze(0).expand(B * N, -1, -1)

        # Attention: Output is (B*N, Horizon, D)
        out_flat, attn_weights = self.attn(q, k, v)

        # Projection to output dim
        out_flat = self.final_proj(out_flat)

        # Restore shape: (B, Horizon, N, OutDim)
        out = rearrange(out_flat, '(b n) h d -> b h n d', b=B, n=N)

        return out, None, attn_weights, None


class Transformer_Block(nn.TransformerEncoderLayer):
    def __init__(self, args: Namespace, exog_size=0, mask_size=0, activation="elu"):
        super().__init__(d_model=args.hidden_size,
                         nhead=4,
                         dim_feedforward=args.hidden_size * 2,
                         batch_first=True,  # 输入形状为 (Batch_Size, Seq_Len, Dim)
                         dropout=args.dropout,
                         activation=activation)
        self.num_experts = getattr(args, 'uas_enum', 4)
        self.N = args.num_nodes
        self.T = args.num_series

        del self.linear1
        del self.linear2

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(args.hidden_size, args.hidden_size * 2),
                get_activation_module(activation),
                nn.Dropout(args.dropout),
                nn.Linear(args.hidden_size * 2, args.hidden_size)
            ) for _ in range(self.num_experts)
        ])

    def _ffn_route(self, x: Tensor, experts: nn.ModuleList, am: Tensor) -> Tensor:
        """
        3D MoE 路由逻辑
        x shape: [K, T, D]  (其中 K = B * N)
        am shape: [N] (每个节点的 expert 分配)
        """
        K, T, D = x.shape
        N = am.shape[0]

        # 计算 Batch Size (B)
        # 假设 K 是 N 的整数倍
        if K % N != 0 and T != N:
            raise ValueError(f"Input batch dim {K} is not divisible by number of nodes {N} in AM.")

        if T != N:
            B = K // N
            am_expanded = am.repeat(B)

            # 初始化输出
            y = torch.zeros(K, T, D, device=x.device, dtype=x.dtype)

            for net_id, net in enumerate(experts):
                # 在平铺的维度 (B*N) 上寻找属于当前 expert 的索引
                idx = (am_expanded == net_id).nonzero(as_tuple=True)[0]

                if idx.numel() == 0:
                    continue

                # 路由计算: 只取出属于该 expert 的样本进行计算
                # x[idx] shape: [Selected_K, T, D]
                y[idx] = net(x[idx])

        else:
            x_trans = x.transpose(0, 1)
            y = torch.zeros(T, K, D, device=x.device, dtype=x.dtype)
            for net_id, net in enumerate(experts):
                # 在平铺的维度 (B*N) 上寻找属于当前 expert 的索引
                idx = (am == net_id).nonzero(as_tuple=True)[0]

                if idx.numel() == 0:
                    continue

                # 路由计算: 只取出属于该 expert 的样本进行计算
                # x[idx] shape: [Selected_K, T, D]
                y[idx] = net(x_trans[idx])
            y = y.transpose(0, 1)

        return y

    def forward(self,
                src: Tensor,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                is_causal: bool = False,
                am: Optional[Tensor] = None) -> Tensor:
        """
        src: [K, T, D] 其中 K = B * N
        """
        if am is None:
            raise ValueError("Transformer_Block requires 'am' (assignment matrix).")

        x = src

        # -----------------------------------------------------------
        # Norm First (Pre-Norm): x + FFN(Norm(x))
        # -----------------------------------------------------------
        if self.norm_first:
            # 1. Self Attention Block
            # x 是 [K, T, D]，直接进入 self_attn
            x_norm = self.norm1(x)
            attn_out = self.self_attn(x_norm, x_norm, x_norm,
                                      attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask,
                                      need_weights=False, is_causal=is_causal)[0]
            x = x + self.dropout1(attn_out)

            # 2. MoE FFN Block
            x_norm = self.norm2(x)
            # 直接传入 3D 数据和 am
            moe_out = self._ffn_route(x_norm, self.experts, am)
            moe_out = self.dropout2(moe_out)

            x = x + moe_out

        # -----------------------------------------------------------
        # Post Norm: Norm(x + FFN(x))
        # -----------------------------------------------------------
        else:
            # 1. Self Attention Block
            attn_out = self.self_attn(x, x, x,
                                      attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask,
                                      need_weights=False, is_causal=is_causal)[0]
            x = self.norm1(x + self.dropout1(attn_out))

            # 2. MoE FFN Block
            moe_out = self._ffn_route(x, self.experts, am)
            moe_out = self.dropout2(moe_out)

            x = self.norm2(x + moe_out)

        return x

class TransformerE(nn.TransformerEncoder):
    def __init__(self, spa_layer, num_layers):
        super().__init__(spa_layer, num_layers=num_layers)

    def forward(
            self,
            src: Tensor,
            mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: Optional[bool] = None,
            am=None) -> Tensor:
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(mask),
            other_name="mask",
            target_type=src.dtype
        )

        mask = F._canonical_mask(
            mask=mask,
            mask_name="mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        output = src
        convert_to_nested = False
        first_layer = self.layers[0]
        src_key_padding_mask_for_layers = src_key_padding_mask
        why_not_sparsity_fast_path = ''
        str_first_layer = "self.layers[0]"
        batch_first = first_layer.self_attn.batch_first
        if not hasattr(self, "use_nested_tensor"):
            why_not_sparsity_fast_path = "use_nested_tensor attribute not present"
        elif not self.use_nested_tensor:
            why_not_sparsity_fast_path = "self.use_nested_tensor (set in init) was not True"
        elif first_layer.training:
            why_not_sparsity_fast_path = f"{str_first_layer} was in training mode"
        elif not src.dim() == 3:
            why_not_sparsity_fast_path = f"input not batched; expected src.dim() of 3 but got {src.dim()}"
        elif src_key_padding_mask is None:
            why_not_sparsity_fast_path = "src_key_padding_mask was None"
        elif (((not hasattr(self, "mask_check")) or self.mask_check)
              and not torch._nested_tensor_from_mask_left_aligned(src, src_key_padding_mask.logical_not())):
            why_not_sparsity_fast_path = "mask_check enabled, and src and src_key_padding_mask was not left aligned"
        elif output.is_nested:
            why_not_sparsity_fast_path = "NestedTensor input is not supported"
        elif mask is not None:
            why_not_sparsity_fast_path = "src_key_padding_mask and mask were both supplied"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"

        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                first_layer.self_attn.in_proj_weight,
                first_layer.self_attn.in_proj_bias,
                first_layer.self_attn.out_proj.weight,
                first_layer.self_attn.out_proj.bias,
                first_layer.norm1.weight,
                first_layer.norm1.bias,
                first_layer.norm2.weight,
                first_layer.norm2.bias,
                first_layer.linear1.weight,
                first_layer.linear1.bias,
                first_layer.linear2.weight,
                first_layer.linear2.bias,
            )
            _supported_device_type = ["cpu", "cuda", torch.utils.backend_registration._privateuse1_backend_name]
            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif src.device.type not in _supported_device_type:
                why_not_sparsity_fast_path = f"src device is neither one of {_supported_device_type}"
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = ("grad is enabled and at least one of query or the "
                                              "input/output projection weights or biases requires_grad")

            if (not why_not_sparsity_fast_path) and (src_key_padding_mask is not None):
                convert_to_nested = True
                output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not(), mask_check=False)
                src_key_padding_mask_for_layers = None

        seq_len = _get_seq_len(src, batch_first)
        is_causal = _detect_is_causal_mask(mask, is_causal, seq_len)

        for mod in self.layers:
            output = mod(output, src_mask=mask, is_causal=is_causal,
                         src_key_padding_mask=src_key_padding_mask_for_layers, am=am)

        if convert_to_nested:
            output = output.to_padded_tensor(0., src.size())

        if self.norm is not None:
            output = self.norm(output)

        return output

class STTransformerBlock(nn.Module):
    def __init__(self, args: Namespace, exog_size=0, mask_size=0, activation="gelu", tree=None, sig=None):
        super().__init__()

        self.encoder_time = Encoder_imp(
            input_size=args.input_dim,
            hidden_size=args.hidden_size,
            sig=sig,
            exog_size=exog_size,
            mask_size=mask_size,
            emb_size=args.hidden_size // 2 if not args.fewshot_exp else None,
            n_nodes=args.num_nodes,
            activation=activation,
            args=args,
            tree=tree,
            whiten_missing=args.whiten_missing
        )

        self.pos_encoder_t = PositionalEncoding(args.hidden_size, max_len=2000)  # 假设序列长度不超过2000
        if args.use_smoe:
            temp_layer = Transformer_Block(args, exog_size, mask_size, activation)
            self.temp_transformer = TransformerE(temp_layer, num_layers=args.rnn_layers)
            spa_layer = Transformer_Block(args, exog_size, mask_size, activation)
            self.spa_transformer = TransformerE(spa_layer, num_layers=args.rnn_layers)
        else:
            temp_layer = nn.TransformerEncoderLayer(d_model=args.hidden_size, nhead=4,
                                                   dim_feedforward=args.hidden_size * 2, batch_first=True,
                                                   dropout=args.dropout)
            self.temp_transformer = nn.TransformerEncoder(temp_layer, num_layers=args.rnn_layers)
            spa_layer = nn.TransformerEncoderLayer(d_model=args.hidden_size, nhead=4,
                                                   dim_feedforward=args.hidden_size * 2,batch_first=True, dropout=args.dropout)
            self.spa_transformer = nn.TransformerEncoder(spa_layer, num_layers=args.rnn_layers)

        self.readout = AttentionReadout(
            input_dim=args.hidden_size,
            output_dim=args.input_dim,
            horizon=args.output_dim,
            hidden_dim=args.hidden_size
        )

    def emb_forward(self, x, input_mask, u):
        x, emb = self.encoder_time(x, mask=input_mask, u=u)
        return x, emb

    def temp_forward(self, x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None,
                     input_mask: Optional[Tensor] = None, u: Optional[Tensor] = None, am=None):
        """
        SAMOE 调用此函数进行时间维度的特征提取
        """

        B, T, N, D = x.shape

        # Prepare for Temporal Transformer: Treat Nodes as Batch
        # Shape: [B*N, T, D]
        x_t = rearrange(x, 'b t n d -> (b n) t d')

        # Add Positional Encoding
        x_t = self.pos_encoder_t(x_t)

        # Transformer Forward
        if am is None:
            out_time = self.temp_transformer(x_t)
        else:
            out_time = self.temp_transformer(x_t, am=am)

        # Reshape back: [B, T, N, D]
        out_time = rearrange(out_time, '(b n) t d -> b t n d', b=B, n=N)

        # SAMOE 需要 out_time 和 emb
        return out_time

    def spa_forward(self, x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None,
                    input_mask: Optional[Tensor] = None, u: Optional[Tensor] = None, am=None):

        # x shape: [B, T, N, D]
        B, T, N, D = x.shape

        # Prepare for Spatial Transformer: Treat Time as Batch
        # Shape: [B*T, N, D]
        x_s = rearrange(x, 'b t n d -> (b t) n d')

        # Transformer Forward (Full Attention over Nodes)
        if am is None:
            out_space = self.spa_transformer(x_s)
        else:
            out_space = self.spa_transformer(x_s, am=am)

        # Reshape back: [B, T, N, D]
        out_space = rearrange(out_space, '(b t) n d -> b t n d', b=B, t=T)

        return out_space

    def rdt_forward(self, x: Tensor):

        return self.readout(x)


class SAMOE_A(nn.Module):
    def __init__(self, args: Namespace, exog_size=0, mask_size=0, tree=None):
        super(SAMOE_A, self).__init__()
        sig = None
        self.temp_enum, self.spat_enum = 1, 1

        # --- 保持原 SAMOE 的 Tree/Sig 初始化逻辑 ---
        if args.use_impt or args.use_smoe:
            if tree is None:
                tree, adj = self._build_tree(args)
                if args.num_nodes == 1081:
                    # 你的路径加载逻辑
                    try:
                        sig = np.load("/home/wangyiming/MModel/NewMoE/data/PvUS/sig.npy")
                        sig = sig.transpose(1, 0)
                        if args.sig_dim == 3:
                            sig = [sig[0], sig[1], sig[2]]
                        else:
                            sig = [sig[0], sig[1]]
                    except:
                        sig = None  # Fallback if file not found

                self.temp_enum, self.temp_am = tree.subnodes()
                self.spat_am, sig = self._cal_node_sig(tree, args.spat_enum, sig, args.cluster_norm)
                self.spat_enum = args.spat_enum

                self.temp_am = torch.tensor(self.temp_am).int().to(args.device)
                self.spat_am = torch.tensor(self.spat_am).int().to(args.device)

                if not args.use_impt:
                    tree = None
                else:
                    from lib.nn.samoe.torch_tree import FastStructuralEntropy
                    self.th_tree = FastStructuralEntropy(tree, adj)
        # ------------------------------------------

        self.args = args

        self.model = STTransformerBlock(args, exog_size=exog_size, mask_size=mask_size, tree=tree, sig=sig)

        if args.use_dmoe:
            self.router_conv = nn.Conv2d(in_channels=args.oe_dim,
                                         out_channels=args.hidden_size,
                                         kernel_size=(args.num_series, 1),
                                         stride=(1, 1),
                                         padding=(0, 0))
            self.router = nn.Linear(args.hidden_size, 2)


    def forward(self,
                x: Tensor,
                edge_index: Tensor,
                edge_weight: Optional[Tensor] = None,
                input_mask: Optional[Tensor] = None,
                u: Optional[Tensor] = None):
        B, T, N, _ = x.shape
        masked_x = x

        oe_weights = None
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
        # ------------------------------

        # 1. Temporal Forward (Transformer over Time)
        masked_x, emb = self.model.emb_forward(masked_x, input_mask, u)
        if hasattr(self, "sparse_router"):
            smoe_probs = torch.softmax(self.sparse_router(emb[0, 0, :, :]), dim=-1)
            # am = smoe_probs.argmax(dim=-1)
            smoe_topk_probs, am = torch.topk(smoe_probs, k=1, dim=-1)
            smoe_topk_probs = smoe_topk_probs.unsqueeze(0).unsqueeze(1)
            am = am.squeeze(-1)
            self.spat_am, self.temp_am = am, am
        else:
            smoe_probs = None
            self.spat_am, self.temp_am = None, None

        out_time = self.model.temp_forward(masked_x, edge_index, edge_weight, input_mask, u, am=self.temp_am)
        if self.args.tf_st:
            out_space = self.model.spa_forward(out_time, edge_index, edge_weight, input_mask, u, am=self.spat_am)
        else:
            out_space = None

        if smoe_probs is not None:
            out_time = out_time * smoe_topk_probs
            out_space = out_space * smoe_topk_probs

        if hasattr(self, 'router') and oe_weights is not None:
            # oe_weights: [B, N, 2] (通常)
            if oe_weights.dim() == 2:
                oe_weights = oe_weights.unsqueeze(1).unsqueeze(2).expand(B, T, N, 2)
            elif oe_weights.dim() == 3:
                oe_weights = oe_weights.unsqueeze(1).expand(B, T, N, 2)

            rdt_input = torch.stack((out_time, out_space), dim=-2)  # [B, T, N, 2, D]
            # oe_weights: [B, T, N, 2] -> unsqueeze -> [B, T, N, 2, 1]
            rdt_input = (oe_weights.unsqueeze(-1) * rdt_input).sum(dim=-2)
        else:
            rdt_input = out_space if out_space is not None else out_time

        return [self.model.rdt_forward(rdt_input), smoe_probs, oe_logits]

    def _cal_node_sig(self, tree, enum, sig=None, cluster_norm=True):
        assign_m = np.zeros(tree.g_num_nodes)
        if sig is None:
            sig = [tree.calulate_significancev0(cluster_norm=cluster_norm),
                   tree.calulate_significance_1d(cluster_norm=False),
                   tree.calulate_significance(cluster_norm=cluster_norm)[:, 0]]
        return assign_m, sig

    def _ffn_route(self, x, experts, am):
        # Expert Routing Logic
        B, T, N, D = x.shape
        y = torch.empty(B, T, N, D, device=x.device, dtype=x.dtype)
        # 确保 am 维度匹配
        current_am = am
        if current_am.shape[0] != N:
            # Fallback logic if am shape mismatch (rare)
            pass

        for net_id, net in enumerate(experts):
            # 找到属于该 expert 的节点索引
            idx = (current_am == net_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            # 对这些节点应用 expert
            # x shape: [B, T, N, D], idx index into N (dim=2)
            y[:, :, idx, :] = net(x[:, :, idx, :])
        return y

    def _build_tree(self, args):
        # 需要 import PartitionTree, loadGraph
        # 假设上下文已有，这里简写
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
        y_global = PartitionTree(adj_matrix=nn_adj)
        y_global.build_encoding_tree(k=args.ET_H)
        return y_global, nn_adj

    def _get_mask_embed(self, x, zero_nor=0.0):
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
        B, T, N, D = x.shape
        mt_raw = mt[:, :, 0, 0]
        ms_raw = ms[:, 0, :, 0]
        global_nonzero_ratio = mt_raw.mean(dim=1)
        diff = mt - ms
        mt_std = mt_raw.std(dim=-1)
        ms_std = ms_raw.std(dim=-1)
        oe_feature = [
            mt, ms, diff, m.unsqueeze(-1) if m.dim() == 3 else m,
            global_nonzero_ratio.view(B, 1, 1, 1).expand(B, T, N, D),
            mt_std.view(B, 1, 1, 1).expand(B, T, N, D),
            ms_std.view(B, 1, 1, 1).expand(B, T, N, D),
        ]
        return oe_feature