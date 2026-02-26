import torch
import numpy as np
from argparse import Namespace
import torch.nn as nn
import math
import torch.nn.functional as F
from typing import Optional
from torch import Tensor
from tsl.nn.models import BaseModel
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from lib.nn.samoe.encoding_tree import PartitionTree
from lib.nn.layers import AttentionReadout

class ScaleDotProductAttention(nn.Module):
    def __init__(self, ):
        super(ScaleDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q, K, V, mask=None):
        K_T = K.transpose(-1, -2)
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K_T) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = self.softmax(scores)
        output = torch.matmul(attn_weights, V)

        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention Layer
    Args:
        d_model: Dimensions of the input embedding vector, equal to input and output dimensions of each head
        n_head: number of heads, which is also the number of parallel attention layers
    """
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()
        self.n_head = n_head
        self.attention = ScaleDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v) # size is [batch_size, seq_len, d_model]
        q, k, v = self.split(q), self.split(k), self.split(v)
        sa_output, attn_weights = self.attention(q, k, v, mask)
        concat_tensor = self.concat(sa_output)
        mha_output = self.fc(concat_tensor)

        return mha_output

    def split(self, tensor):
        """
        split tensor by number of head(n_head)

        :param tensor: [batch_size, seq_len, d_model]
        :return: [batch_size, n_head, seq_len, d_model//n_head]
        batch_size, seq_len, _ = q.shape
        q = q.reshape(batch_size, seq_len, n_head, d_model // n_head)
        k = k.reshape(batch_size, seq_len, n_head, d_model // n_head)
        v = v.reshape(batch_size, seq_len, n_head, d_model // n_head)
        """

        batch_size, seq_len, d_model = tensor.size()
        d_tensor = d_model // self.n_head
        split_tensor = tensor.view(batch_size, seq_len, self.n_head, d_tensor).transpose(1, 2)
        # it is similar with group convolution (split by number of heads)

        return split_tensor

    def concat(self, sa_output):
        """ merge multiple heads back together

        Args:
            sa_output: [batch_size, n_head, seq_len, d_tensor]
            return: [batch_size, seq_len, d_model]
        """
        batch_size, n_head, seq_len, d_tensor = sa_output.size()
        d_model = n_head * d_tensor
        concat_tensor = sa_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        return concat_tensor


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True)
        out = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_diff, drop_prob=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_diff)
        self.fc2 = nn.Linear(d_diff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Temporal_Transformer_Encoder_Layer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, drop_prob=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_head)
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(drop_prob)
        self.dropout2 = nn.Dropout(drop_prob)

    def forward(self, x, mask=None):
        x_residual1 = x
        x = self.mha(q=x, k=x, v=x, mask=mask)
        x = self.ln1(x_residual1 + self.dropout1(x))
        x_residual2 = x
        x = self.ffn(x)
        x = self.ln2(x_residual2 + self.dropout2(x))
        return x


class MoE_MSAT(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, drop_prob=0.1, expert_num=1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_head)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(drop_prob)
        self.dropout2 = nn.Dropout(drop_prob)
        self.ffn_group = nn.ModuleList([PositionwiseFeedForward(d_model, ffn_hidden, drop_prob=drop_prob) for i in range(expert_num)])
        self.expert_num = expert_num

    def forward(self, x, mask=None, map=None):
        B, T, N, D = x.shape
        x = x.transpose(1, 2).reshape(-1, T, D)

        x_residual1 = x
        x = self.mha(q=x, k=x, v=x, mask=mask)
        x = self.ln1(x_residual1 + self.dropout1(x))
        x = x.reshape(B, N, T, D)
        x_residual2 = x
        if map is None:
            x = self.ffn_group[0](x)
        else:
            x = self._ffn_route(x, self.ffn_group, map)
        x = self.ln2(x_residual2 + self.dropout2(x))
        return x.transpose(1, 2)

    def _ffn_route(self, x, experts, am):
        B, T, N, D = x.shape
        y = torch.empty(B, T, N, D, device=x.device, dtype=x.dtype)
        for net_id, net in enumerate(experts):
            idx = (am == net_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y[:, idx, :, :] = net(x[:, idx, :, :])

        return y

class FeedForward(nn.Module):
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i + 1]) for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)
        self.outdim = fea[self.L]

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)
            if i != self.L - 1:
                x = F.relu(x)
        if self.res_ln:
            x = inputs[:, :, :, :self.outdim] + x
            x = self.ln(x)
        return x


class LrSGAT_Meta_easy_v2(nn.Module):
    def __init__(self, heads, in_dim, out_dim, samples, dropout, edge_num, expert_num=1):
        super().__init__()
        features = in_dim
        self.h = heads
        self.d = features // heads
        self.s = samples
        self.proj_indim = edge_num

        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])
        self.ln = nn.LayerNorm(features, eps=1e-5)
        self.proj = nn.Linear(edge_num, 1)
        self.dpt = nn.Dropout(dropout)

        self.ff_group = nn.ModuleList([FeedForward([features, features, out_dim], True) for i in range(expert_num)])
        self.expert_num = expert_num

    def forward(self, x, statica, map=None, statica_mask=False):
        '''
        x: [B,T,N,D]
        return: [B,T,N,D]
        '''
        Q = self.qfc(x)
        # Q_c = Q.clone()
        K = self.kfc(x)
        V = self.vfc(x)
        A_pro, M_pro = None, None

        Q = torch.cat(torch.split(Q, self.d, -1), 0)
        K = torch.cat(torch.split(K, self.d, -1), 0)
        V = torch.cat(torch.split(V, self.d, -1), 0)

        B, T, N, D = K.shape
        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, T, N, N, D)


        K_sample = K_expand[:, :, torch.arange(N).unsqueeze(1), statica, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()

        Sampled_Nodes = int(self.s * math.log(N, 2))
        M = self.proj(Q_K_sample).squeeze(-1)
        M_sample = M.topk(Sampled_Nodes, sorted=False)[1]
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(T)[None, :, None],
                   M_sample, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        Q_K /= (self.d ** 0.5)
        attn = torch.softmax(Q_K, dim=-1)
        # value = torch.matmul(attn, V)

        cp = attn.argmax(dim=-2, keepdim=True).transpose(-2, -1)

        value = torch.matmul(attn, V).unsqueeze(-3).expand(B, T, N, M_sample.shape[-1], V.shape[-1])[
                torch.arange(B)[:, None, None, None],
                torch.arange(T)[None, :, None, None],
                torch.arange(N)[None, None, :, None], cp, :].squeeze(-2)

        value = torch.cat(torch.split(value, value.shape[0] // self.h, 0), -1)
        value = self.ofc(value)

        value = self.dpt(value)
        value = self.ln(value)

        if map is None:
            value = self.ff_group[0](value)
        else:
            B, T, N, D = value.shape
            expert_inputs = [value[map[:, i].bool()] for i in range(self.expert_num)]
            expert_outputs = [self.ff_group[i](expert_inputs[i]) for i in range(self.expert_num)]
            ffn_outputs = torch.zeros_like(torch.randn(B, T, N, int(D/2))).to(value.device)
            for i in range(self.expert_num):
                if expert_outputs[i].shape[0] == 0:
                    continue
                ffn_outputs[map[:, i].bool()] = expert_outputs[i]
            value = ffn_outputs

        return value, A_pro, M_pro


class LrSGAT_Meta(nn.Module):
    def __init__(self, heads, in_dim, out_dim, samples, dropout, edge_num, expert_num=1):
        super().__init__()
        features = in_dim
        self.h = heads
        self.d = features // heads
        self.s = samples
        self.o = out_dim

        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])
        self.ln = nn.LayerNorm(features, eps=1e-5)
        # self.ff = FeedForward([features, features, out_dim], True)
        self.proj = nn.Linear(edge_num, 1)
        self.dpt = nn.Dropout(dropout)

        self.sqfc = FeedForward([features, features])
        self.skfc = FeedForward([features, features])
        self.svfc = FeedForward([features, features])
        self.sofc = FeedForward([features, features])

        self.ff_group = nn.ModuleList([FeedForward([features, features, out_dim], True) for i in range(expert_num)])
        self.expert_num = expert_num

    def forward(self, x, statica, map=None, statica_mask=False):
        '''
        x: [B,T,N,D]
        return: [B,T,N,D]
        '''
        Q = self.qfc(x)
        Q_c = Q.clone()
        K = self.kfc(x)
        V = self.vfc(x)

        Q = torch.cat(torch.split(Q, self.d, -1), 0)
        K = torch.cat(torch.split(K, self.d, -1), 0)
        V = torch.cat(torch.split(V, self.d, -1), 0)

        B, T, N, D = K.shape
        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, T, N, N, D)
        K_sample = K_expand[:, :, torch.arange(N).unsqueeze(1), statica, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()

        Sampled_Nodes = int(self.s * math.log(N, 2))
        M = self.proj(Q_K_sample).squeeze(-1)

        M_top = M.topk(Sampled_Nodes, sorted=False)[1]
        M_sample = M_top
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(T)[None, :, None],
                   M_sample, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        Q_K /= (self.d ** 0.5)
        attn = torch.softmax(Q_K, dim=-1)
        value = torch.matmul(attn, V)
        value = torch.cat(torch.split(value, value.shape[0] // self.h, 0), -1)
        value = self.ofc(value)

        projector = torch.cat(torch.split(Q_reduce, Q_reduce.shape[0] // self.h, 0), -1)
        M_pro = value.clone()
        K_reduce = K[torch.arange(B)[:, None, None],
                   torch.arange(T)[None, :, None],
                   M_sample, :]
        K_reduce = torch.cat(torch.split(K_reduce, K_reduce.shape[0] // self.h, 0), -1)
        A_pro = torch.softmax(torch.matmul(Q_c, K_reduce.transpose(-1, -2)) / (self.d ** 0.5), dim=-1)


        sK = self.skfc(projector)
        sV = self.svfc(value)
        sK = torch.cat(torch.split(sK, self.d, -1), 0)
        sV = torch.cat(torch.split(sV, self.d, -1), 0)

        sQK = torch.softmax(torch.matmul(Q, sK.transpose(-1, -2)) / (self.d ** 0.5), dim=-1)
        value = torch.matmul(sQK, sV)
        value = torch.cat(torch.split(value, value.shape[0] // self.h, 0), -1)
        value = self.sofc(value)
        value = self.dpt(value)
        value = self.ln(value)

        if map is None:
            value = self.ff_group[0](value)
        else:
            value = self._ffn_route(value, self.ff_group, map)

        return value, A_pro, M_pro

    def _ffn_route(self, x, experts, am):
        B, T, N, _ = x.shape
        y = torch.empty(B, T, N, self.o, device=x.device, dtype=x.dtype)
        for net_id, net in enumerate(experts):
            idx = (am == net_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y[:, :, idx, :] = net(x[:, :, idx, :])

        return y


class Attention_Expert_Block(nn.Module):
    def __init__(self, Etype: str, args: Namespace, num_experts=1):
        super().__init__()
        assert Etype in ["Temporal", "Spatial", "Spatial-v2"], "Bad Type!"
        if Etype == "Temporal":
            self.Attention_layers = nn.ModuleList([MoE_MSAT(d_model=args.emb_dim * 2,
                                                            ffn_hidden=args.emb_dim * args.mlp_ratio,
                                                            n_head=args.num_heads,
                                                            drop_prob=args.dropout,
                                                            expert_num=num_experts,
                                                            )
                                                   for i in range(args.num_layers)])
        elif Etype == "Spatial":
            self.Attention_layers = nn.ModuleList([LrSGAT_Meta(heads=args.num_heads,
                                                               in_dim=args.emb_dim * 4,
                                                               out_dim=args.emb_dim * 2,
                                                               samples=args.sample,
                                                               dropout=args.dropout,
                                                               edge_num=int(math.log(args.num_nodes, 2)),
                                                               expert_num=num_experts,
                                                               )
                                                   for i in range(args.num_layers)])

        self.num_layers = args.num_layers
        self.type = Etype

    def forward(self, x, map=None, temp_adj=None, add_x=None, adj_mask=False):
        if self.type == "Temporal":
            for i in range(self.num_layers):
                x = self.Attention_layers[i](x, map=map)
            return x
        else:
            A_pro, M_pro = None, None
            for i in range(self.num_layers):
                x = torch.cat((x, add_x), dim=-1)
                add_x = x[:, :, :, :int(x.shape[-1] / 2)]
                x, A_pro, M_pro = self.Attention_layers[i](x, temp_adj, map, statica_mask=adj_mask)
            return x, A_pro, M_pro

def get_mask_embed(x, zero_nor=0.0):
    b, t, n = x.shape
    mt = (x != zero_nor).sum(dim=-1) / x.size(-1)
    ms = (x.transpose(-1, -2) != zero_nor).sum(dim=-1) / x.size(-2)
    mt = mt.unsqueeze(-1).expand(b, t, n).unsqueeze(-1)
    ms = ms.unsqueeze(-2).expand(b, t, n).unsqueeze(-1)

    return mt, ms

def loadGraph(spatial_graph):
    # calculate spatial and temporal graph wavelets
    adj = np.load(spatial_graph, allow_pickle=True)
    adj = adj + np.eye(adj.shape[0])
    sampled_nodes_number = int(math.log(adj.shape[0], 2))
    graph = csr_matrix(adj)
    dist_matrix = dijkstra(csgraph=graph)
    dist_matrix[dist_matrix==0] = dist_matrix.max() + 10
    localadj = np.argpartition(dist_matrix, sampled_nodes_number, -1)[:, :sampled_nodes_number]
    return localadj

class SignificanceEncoder(nn.Module):
    def __init__(self, spa_tree, args: Namespace, tem_tree=None, out_dim=None, sig=None):
        super(SignificanceEncoder, self).__init__()
        self.args = args
        self.spa_tree = spa_tree
        self.tem_tree = tem_tree
        if out_dim is None:
            out_dim = args.se_dim
        if tem_tree is None:
            sig_dim = args.sig_dim
            self.lin1 = nn.Linear(sig_dim, args.hidden_size)
            self.lin2 = nn.Linear(args.hidden_size, out_dim)
            # self.lin1 = nn.Linear(sig_dim, out_dim)
        else:
            self.lin1 = nn.Linear(3, args.se_dim)

        # sig_dim = self.lin1.weight.shape[-1]
        # self.sig_weight = nn.Parameter(torch.zeros(1, sig_dim), requires_grad=True)

        if sig is None:
            spa_sig_2 = spa_tree.calulate_significance()
            spa_sig_1 = spa_tree.calulate_significancev0()
            self.sig = torch.cat([torch.tensor(spa_sig_1, dtype=torch.float32), torch.tensor(spa_sig_2, dtype=torch.float32)], dim=-1).to(args.device)
        else:
            sig_np = np.stack(sig, axis=1)
            if self.lin1.weight.shape[-1] ==2:
                self.sig = torch.from_numpy(sig_np[:, :2]).float().to(args.device)
                # centrality = torch.from_numpy(np.sum(spa_tree.adj_matrix, axis=-1)).float().to(args.device)
                # zero_fill = torch.zeros_like(centrality).to(args.device)
                # self.sig = torch.stack([centrality, zero_fill], dim=1)
                self.sig = nn.Parameter(torch.zeros_like(self.sig), requires_grad=True)
                nn.init.uniform_(self.sig, 0, .02)
            elif self.lin1.weight.shape[-1] == 3:
                self.sig = torch.from_numpy(sig_np[:, :]).float().to(args.device)
                # median_val = torch.median(self.sig, dim=0)[0]
                # values, indices = torch.topk(self.sig, k=int(math.log2(self.sig.shape[0])), dim=0, largest=True)
                # median_expanded = median_val.unsqueeze(0).expand_as(indices)
                # self.sig.scatter_(0, indices, median_expanded)


        # self.sig = torch.cat([torch.tensor(spa_sig_1[:, None], dtype=torch.float32), torch.tensor(spa_sig_2, dtype=torch.float32)], dim=-1).to(args.device)
        # self.adp_sig = nn.Parameter(torch.zeros_like(self.sig), requires_grad=True)
        if hasattr(self, 'sig_weight'):
            nn.init.uniform_(self.sig_weight, 0, .02)

    def forward(self, adj=None, device=torch.device('cuda:0')):
        if self.sig.device != device:
            self.sig = self.sig.to(device=device)
        if adj is None:
            sig = self.sig
            if hasattr(self, 'sig_weight'):
                sig = sig * self.sig_weight
        else:
            sig = self.tree.calculate_significance(adj)
        # sig = torch.cat((sig, self.adp_sig), dim=-1)
        sigenc  = self.lin1(sig)
        if hasattr(self, 'lin2'):
            return self.lin2(torch.relu(sigenc))
        else:
            return sigenc

class S2Encoder(nn.Module):
    def __init__(self, spa_tree, args: Namespace, sig=None):
        super(S2Encoder, self).__init__()
        self.args = args
        self.spa_tree = spa_tree
        self.sig_enc = SignificanceEncoder(self.spa_tree, args, sig=sig)
        self.nodes_embedding = nn.Parameter(torch.zeros(args.num_nodes, args.se_dim), requires_grad=True)
        nn.init.uniform_(self.nodes_embedding, -.01, .01)

    def forward(self, adj=None):
        s2enc = self.sig_enc(adj, device=self.nodes_embedding.device)
        s2enc = torch.cat([s2enc, self.nodes_embedding], dim=-1)
        return s2enc

class Meta_SEE_MoE_v2(BaseModel):
    '''
        替换了结构熵位置编码，换成结构熵重要性编码
    '''
    def __init__(self, args: Namespace):
        super().__init__()
        args.oe_in = 7
        self.args = args
        self.id = args.input_dim
        self.ed = args.emb_dim
        self.sed = args.se_dim
        self.od = args.output_dim
        self.nh = args.num_heads
        self.nl = args.num_layers
        self.nn = args.num_nodes
        self.ns = args.num_series
        self.device = args.device
        self.rr = args.readout_ratio

        self.adj = loadGraph(args.adj_path)
        nn_adj = np.zeros((args.num_nodes, args.num_nodes))
        rows = np.repeat(np.arange(args.num_nodes), self.adj.shape[1])
        cols = self.adj.flatten()
        nn_adj[rows, cols] = 1
        nn_adj = np.maximum(nn_adj, nn_adj.transpose(1, 0))
        nn_adj = nn_adj + np.eye(self.adj.shape[0])
        self.tree = PartitionTree(adj_matrix=nn_adj)
        self.tree.build_encoding_tree(k=args.ET_H)

        self.temp_enum, self.temp_am = self.tree.subnodes()
        self.spat_am, sig = self._cal_node_sig(self.tree, args.spat_enum)
        self.spat_enum = args.spat_enum

        self.temp_am = torch.tensor(self.temp_am).int().to(args.device)
        self.spat_am = torch.tensor(self.spat_am).int().to(args.device)

        self.start_Conv_T = nn.Conv2d(args.input_dim, self.ed, kernel_size=(1, 1))
        self.start_Conv_S = nn.Conv2d(args.input_dim, self.ed, kernel_size=(1, 1))

        self.positional_encoding = nn.Parameter(torch.empty(self.ns, self.ed - 2*self.sed), requires_grad=True)
        self.structural_encoding = S2Encoder(self.tree, args, sig=sig)

        self.Tlayers = Attention_Expert_Block("Temporal", args, num_experts=self.temp_enum)
        self.Slayers = Attention_Expert_Block("Spatial", args, num_experts=self.spat_enum)
        self.OE_conv = nn.Conv2d(in_channels=args.oe_in,
                                     out_channels=args.emb_dim,
                                     kernel_size=(args.num_series, 1),
                                     stride=(1, 1),
                                     padding=(0, 0))
        self.Olayers = nn.Linear(args.emb_dim, 2)
        # self.outputlayer = nn.Sequential(
        #     nn.LayerNorm(self.ed * 2 *self.ns),
        #     nn.ReLU(),
        #     nn.Linear(self.ed * 2 *self.ns, self.ed * self.rr),
        #     nn.ReLU(),
        #     nn.Linear(self.ed * self.rr, args.output_dim)
        # )

        self.outputlayer = AttentionReadout(
            input_size=self.ed * 2,
            hidden_size=self.ed * 2 * 2,
            output_size=1,
            dim_size=self.ns,
            horizon=args.output_dim,
            dim=1,
            fully_connected=False,
            multi_step_scores=True,
            ff_layers=2,
            activation="elu",
            dropout=args.dropout
        )

        nn.init.uniform_(self.positional_encoding, -.02, .02)
        self.adj = torch.from_numpy(self.adj).int()

    def forward(self,
                x,
                input_mask: Optional[Tensor],
                u: Optional[Tensor]):

        x = x * input_mask
        u = u.unsqueeze(2).expand(x.shape[0], x.shape[1], x.shape[2], -1)

        mt, ms = get_mask_embed(x[:, :, :, 0], zero_nor=0.0)
        oe_feature = self._construct_map(x[:, :, :, :1], mt, ms, input_mask.int())

        embed_in = torch.cat((x, u), dim=-1)
        oe_in = torch.cat(oe_feature, dim=-1)

        Tin = self.start_Conv_T(embed_in.transpose(1, 3)).transpose(1, 3)
        Sin = self.start_Conv_S(embed_in.transpose(1, 3)).transpose(1, 3)

        str_embed = self.structural_encoding()
        str_embed = str_embed.unsqueeze(0).expand(x.shape[0], x.shape[1], *str_embed.shape)
        PE = self.positional_encoding.unsqueeze(0).expand(x.shape[0], x.shape[2], *self.positional_encoding.shape).transpose(1, 2)

        PE = torch.cat((PE, str_embed), dim=-1)
        Tin = torch.cat((Tin, PE), dim=-1)
        Sin = torch.cat((Sin, PE), dim=-1)

        oe_conv_res = self.OE_conv(oe_in.permute(0, 3, 1, 2)).squeeze(-2).transpose(1, 2)
        oe_weights = F.softmax(self.Olayers(oe_conv_res), dim=-1)
        B, T, N, D = Sin.shape

        Tout = self.Tlayers(Tin, self.temp_am)
        Sout, A, M = self.Slayers(Sin, self.spat_am, self.adj, add_x=Tout)

        if oe_weights.dim() != x.dim():
            oe_weights = oe_weights.unsqueeze(1).expand(B, T, N, 2)


        outputs = torch.stack((Tout, Sout), dim=-2)
        outputs = (oe_weights.unsqueeze(-1) * outputs).sum(dim=-2)
        # outputs = outputs.transpose(1, 2).reshape(B, N, -1)

        outputs, state, alpha = self.outputlayer(outputs)
        return outputs

    def _cal_node_sig(self, tree: PartitionTree, enum: int):
        assign_m = np.zeros(tree.g_num_nodes)
        sig = [tree.calulate_significancev0(), tree.calulate_significance()]
        for n in range(tree.g_num_nodes):
            if sig[0][n] >= 0 and sig[1][n] >= 0:
                assign_m[n] = 0
            elif sig[0][n] < 0 and sig[1][n] >= 0:
                assign_m[n] = 1
            elif sig[0][n] < 0 and sig[1][n] < 0:
                assign_m[n] = 2
            elif sig[0][n] >= 0 and sig[1][n] < 0:
                assign_m[n] = 3

        return assign_m, sig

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

def safe_load_transfer_model(pretrained_path, model):
    pretrained_dict = torch.load(pretrained_path, map_location='cpu', weights_only=False)

    model_dict = model.state_dict()

    filtered_dict = {}
    for k, v in pretrained_dict['state_dict'].items():
        try:
            if k[:5] == 'model':
                k = k[6:]
            if k in model_dict and v.shape == model_dict[k].shape:
                filtered_dict[k] = v
            else:
                print(f"[Skip] {k}: pretrained {v.shape} vs model {model_dict[k].shape}")
        except Exception as e:
            print(f"[Error] {k} -> {e}")

    model_dict.update(filtered_dict)

    return model_dict