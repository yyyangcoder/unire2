import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn

import torch.nn.functional as F
from torch.nn.init import trunc_normal_


    
class AnoTokenDecoder(nn.Module):
    def __init__(
            self,
            embed_dim,
            attn_scale=1.0,
            ):
        super().__init__()
        self.attn_scale = attn_scale
        self.ablation_scales = ablation_scales
        self.parsed_scales = []
        self.local_kernel = 3
        self.region_kernel = 5
        self.x_norm = nn.LayerNorm(embed_dim)
        self.channel_weights = nn.Parameter(torch.ones(embed_dim))
        self.x_gamma = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(-2.0)) # 对应 sigmoid 后约 0.11

        self.pos_token = nn.Parameter(torch.zeros(1, 4096, embed_dim), requires_grad=True)

        self.res_gate_proj = nn.Linear(1, 1)
        self.res_gate_proj.is_protected = True
        nn.init.constant_(self.res_gate_proj.weight, 4)
        nn.init.constant_(self.res_gate_proj.bias, -4)
        
        self.logic_mha = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        pos_token_key = prefix + 'pos_token'
        if pos_token_key in state_dict:
            loaded_pos = state_dict[pos_token_key]
            if loaded_pos.shape != self.pos_token.shape:
                target_len = self.pos_token.shape[1]
                loaded_len = loaded_pos.shape[1]
                if loaded_len < target_len:
                    state_dict[pos_token_key] = F.pad(loaded_pos, (0, 0, 0, target_len - loaded_len))
                else:
                    state_dict[pos_token_key] = loaded_pos[:, :target_len, :]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x, inps, context_tokens=None, global_cls=None, pos_info=None):
        B, N, C = x.shape
        x_norm = F.normalize(x, p=2, dim=-1)
        inps_norm = F.normalize(inps, p=2, dim=-1)
        attn_logits = torch.bmm(x_norm, inps_norm.transpose(1, 2)) * self.attn_scale
            
        attn_weights = F.softmax(attn_logits, dim=-1)
        x_projected = torch.bmm(attn_weights, inps) 
        res = x - x_projected

        pos_base = pos_info + self.pos_token[:, :N, :].expand(B, -1, -1)
        H = W = int(math.sqrt(N))
        x_2d = x.detach().transpose(1, 2).view(B, C, H, W)

        fused_features = 0 
        pad_size = self.region_kernel // 2
        x_pad = F.pad(x_2d, (pad_size, pad_size, pad_size, pad_size), mode='replicate')
        pool_local = F.avg_pool2d(x_pad, kernel_size=self.region_kernel, stride=1, padding=0)
        fused_features = fused_features + pool_local

        pad_size = self.local_kernel // 2
        x_pad = F.pad(x_2d, (pad_size, pad_size, pad_size, pad_size), mode='replicate')
        pool_local = F.avg_pool2d(x_pad, kernel_size=self.local_kernel, stride=1, padding=0)
        fused_features = fused_features + pool_local

        multi_scale_context = fused_features.flatten(2).transpose(1, 2)

        x_delta = self.x_norm(multi_scale_context) * self.channel_weights
        pos = pos_base + self.x_gamma * x_delta
        
        context_fused = torch.cat([
            context_tokens,
            global_cls.detach(),
            inps,
        ], dim=1)

        logic_query_delta, _ = self.logic_mha(query=pos, key=context_fused, value=context_fused)
        logic_query = F.normalize(pos + logic_query_delta, dim=-1)

        logic_logits = torch.bmm(logic_query, inps_norm.detach().transpose(1, 2)) * self.attn_scale
        logic_prob = F.softmax(logic_logits, dim=-1)

        diff_prob = attn_weights - logic_prob  # [B, N, K]
        res_logic = torch.bmm(diff_prob, inps)    # [B, N, C]
        
        res = res + torch.sigmoid(self.beta) * res_logic
        
        logic_info = {
            'logic_prob': logic_prob.detach(),
            'attn_weights': attn_weights.detach(),
            'diff_prob': diff_prob.detach(),
            'beta_gate': torch.sigmoid(self.beta).item(),
            'res_logic_norm': res_logic.norm(dim=-1).detach(),
            'res_norm': res.norm(dim=-1).detach()
        }
        return res, logic_logits, logic_info


from functools import partial
class ReconstructDecoder(nn.Module):
    def __init__(
        self, 
        embed_dim, 
        num_heads, 
        num_prototypes,
    ):
        super().__init__()
        self.bottleneck = Mlp(embed_dim, embed_dim * 4, embed_dim, drop=0.)
        self.blocks = nn.ModuleList([
            Prototype_Block(
                dim=embed_dim,
                num_heads=num_heads,
                num_prototypes=num_prototypes,
                mlp_ratio=4.,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
            ) for _ in range(8)])
            
    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def forward(
        self, tokens, proto, side, logic_prior=None, res_de=None, res_de_layers=None, pos_info=None
    ):
        batch_size = tokens.shape[0]
        tokens = self.bottleneck(tokens)
        if pos_info is not None:
            tokens = tokens + pos_info

            
        de_list = []
        for i, blk in enumerate(self.blocks):
            if res_de is not None and res_de_layers is not None and i in res_de_layers:
                tokens = tokens - res_de
            tokens = blk(
                tokens, proto, logic_prior=logic_prior
            )
            de_list.append(tokens)
            
        de_list = de_list[::-1]
        d = [self.fuse_feature([de_list[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]
        if not self.remove_class_token:  
            d = [e[:, self.total_non_spatial:, :] for e in d]
        d = [e.permute(0, 2, 1).reshape([batch_size, -1, side, side]).contiguous() for e in d]
        return d
    
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Prototype_Block(nn.Module):
    def __init__(self, dim, num_heads, num_prototypes, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Prototype_Attention(
            dim, num_heads=num_heads, num_prototypes=num_prototypes, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, prototype, return_attention=False, logic_prior=None):
        # apply attention
        y, attn = self.attn(
            self.norm1(x), self.norm1(prototype), 
            logic_prior=logic_prior
        )
        x = self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        if return_attention:
            return x, attn
        else:
            return x


class Prototype_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, num_prototypes=6, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        # self.scale = qk_scale or head_dim ** -0.5
        self.learn_scale = nn.Parameter(torch.ones(num_heads, 1, 1), requires_grad=True)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim *2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.raw_logic_gamma = nn.Parameter(torch.ones(num_heads, 1, num_prototypes) * -1, requires_grad=True)
            
    def forward(self, x, prototype_token, logic_prior=None):
        B, N, C = x.shape
        prototype_num = prototype_token.shape[1]
        # q, k, b [B, head_num, num_token, C]
        q = self.q(x).reshape(B, N, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)[0]
        kv = self.kv(prototype_token).reshape(B, prototype_num, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn_logits = (q @ k.transpose(-2, -1)) * self.learn_scale
        
        bp = logic_prior
        bp = (bp - bp.mean(dim=-1, keepdim=True)) / bp.std(dim=-1, keepdim=True).clamp_min(1e-6)
        logic_bias = bp.unsqueeze(1)
        logic_gamma = torch.sigmoid(self.raw_logic_gamma)
        attn_logits =  attn_logits + logic_gamma * logic_bias
            
        attn = F.relu(attn_logits)
        attn = self.attn_drop(attn)
        x_out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        x = self.proj(x_out)
        x = self.proj_drop(x)
        return x, attn
    

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)