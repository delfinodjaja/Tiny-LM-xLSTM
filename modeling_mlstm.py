from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_mlstm import MLSTMConfig


class CausalConv1D(nn.Module):
    """Takes and returns (batch, time, channels). Padding then right-trim keeps it causal."""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=self.padding, dilation=dilation, **kwargs)

    def forward(self, x):
        x = self.conv(x.transpose(1, 2))
        if self.padding > 0:
            x = x[:, :, :-self.padding]
        return x.transpose(1, 2)


class BlockDiagonal(nn.Module):
    def __init__(self, in_features, out_features, num_blocks):
        super().__init__()
        assert in_features % num_blocks == 0 and out_features % num_blocks == 0
        self.nb = num_blocks
        self.bi, self.bo = in_features // num_blocks, out_features // num_blocks
        bound = 1 / sqrt(self.bi)
        self.weight = nn.Parameter(torch.empty(num_blocks, self.bi, self.bo).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(num_blocks, self.bo).uniform_(-bound, bound))

    def forward(self, x):
        B, T, _ = x.shape
        x = x.reshape(B, T, self.nb, self.bi)
        y = torch.einsum('btgi,gio->btgo', x, self.weight) + self.bias
        return y.reshape(B, T, self.nb * self.bo)


class MLSTMBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8, qkv_block=4):
        super().__init__()
        inner = embed_dim * 2
        assert inner % num_heads == 0 and inner % qkv_block == 0
        self.inner, self.H, self.dh = inner, num_heads, inner // num_heads

        self.layer_norm = nn.LayerNorm(embed_dim)
        self.up_main = nn.Linear(embed_dim, inner)
        self.up_gate = nn.Linear(embed_dim, inner)
        self.causal_conv = CausalConv1D(inner, inner, 4, groups=inner)

        nb = inner // qkv_block
        self.q = BlockDiagonal(inner, inner, nb)
        self.k = BlockDiagonal(inner, inner, nb)
        self.v = BlockDiagonal(inner, inner, nb)
        self.i_gate = nn.Linear(3*inner, num_heads)      # one gate per head
        self.f_gate = nn.Linear(3*inner, num_heads)
        self.o_gate = nn.Linear(inner, inner)
        self.head_norm = nn.GroupNorm(num_heads, inner)
        self.skip_scale = nn.Parameter(torch.ones(inner))
        self.down = nn.Linear(inner, embed_dim)

    @staticmethod
    def mlstm_parallel(q, k, v, i_t, f_t):
        # q,k,v: (B,H,T,dh); i_t,f_t: (B,H,T) in fp32
        T = q.shape[2]
        cum = torch.cumsum(F.logsigmoid(f_t), dim=-1)
        logD = cum.unsqueeze(-1) - cum.unsqueeze(-2) + i_t.unsqueeze(-2)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
        logD = logD.masked_fill(~causal, float("-inf"))
        m = logD.max(dim=-1, keepdim=True).values
        S = (q @ k.transpose(-1, -2)).float() * torch.exp(logD - m)
        norm = torch.maximum(S.sum(-1, keepdim=True).abs(), torch.exp(-m))
        return (S / norm).to(v.dtype) @ v              # (B,H,T,dh)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        gate = F.silu(self.up_gate(x))
        up_main = self.up_main(x)
        conv_out = F.silu(self.causal_conv(up_main))

        B, T, _ = conv_out.shape
        heads = lambda t: t.view(B, T, self.H, self.dh).transpose(1, 2)

        q_raw = self.q(conv_out)
        k_raw = self.k(conv_out)
        v_raw = self.v(up_main)

        qkv = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # (B, T, 3*inner)
        i_t = self.i_gate(qkv).float().transpose(1, 2).contiguous()
        f_t = self.f_gate(qkv).float().transpose(1, 2).contiguous()

        q = heads(q_raw)
        k = heads(k_raw) / sqrt(self.dh)  # scale after the concat
        v = heads(v_raw)

        h = self.mlstm_parallel(q, k, v, i_t, f_t)
        h = h.transpose(1, 2).reshape(B, T, self.inner)
        h = h * torch.sigmoid(self.o_gate(conv_out))
        h_norm = self.head_norm(h.reshape(B * T, self.inner)).view(B, T, self.inner)
        h = h_norm + self.skip_scale * conv_out
        return self.down(h * gate) + residual


class MLSTMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MLSTMConfig
    _tied_weights_keys = {"head.weight": "embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.blocks = nn.ModuleList(
            [MLSTMBlock(config.embed_dim, config.num_heads) for _ in range(config.num_blocks)])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.post_init()

    def _supports_default_dynamic_cache(self):
        return False  # stops generate() from building a KV cache

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        return {"input_ids": input_ids}  # no cache, so always pass the whole sequence

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, labels=None, **kwargs):
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.final_norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logits)