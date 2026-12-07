import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

from dinov2.models.vision_transformer import DinoVisionTransformer
from dinov2.models.vision_transformer import DinoVisionTransformer as DinoVisionTransformer3

class AD_Encoder(DinoVisionTransformer):
    def __init__(self,
                **kwargs # 接收构建 DINO 网络所需的所有参数（如 patch_size, embed_dim 等）
                 ):
        super().__init__(**kwargs)
        
    def freeze_and_trainable(self):
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        for name, param in self.named_parameters():
            if "special" in name:
                param.requires_grad = True

    @property
    def dtype(self):
        return next(self.parameters()).dtype
    
    def init_add(self, start_layer, end_layer, num_special_tokens, 
                 use_special_qkv=False, 
                 use_special_proj=True,
                 use_special_ffn=False,
                 num_latent_tokens=1):
        
        self.num_special_tokens = num_special_tokens
        self.num_latent_tokens = num_latent_tokens
        self.start_layer = start_layer
        self.end_layer = end_layer
        
        self.layer0=self.start_layer

        if num_special_tokens <= 0:
            self.normal_special=None
            self.latent_special=None
            return
        
        self.normal_special = nn.Parameter(self.cls_token.expand(1, self.num_special_tokens, -1).clone())
        nn.init.normal_(self.normal_special, std=0.02) 

        base_pos = self.pos_embed[:, 0:1, :].expand(1, self.num_special_tokens, -1).clone()
        pos_noise = torch.randn_like(base_pos) * 0.02
        self.normal_special_pos = nn.Parameter(base_pos + pos_noise)
        nn.init.normal_(self.normal_special_pos) 
        
        self.latent_special = nn.Parameter(self.cls_token.expand(1, self.num_latent_tokens, -1).clone())
        nn.init.normal_(self.latent_special, std=0.02) 

        latent_base_pos = self.pos_embed[:, 0:1, :].expand(1, self.num_latent_tokens, -1).clone()
        latent_pos_noise = torch.randn_like(latent_base_pos) * 0.02
        self.latent_special_pos = nn.Parameter(latent_base_pos + latent_pos_noise)
        nn.init.normal_(self.latent_special_pos) 
        
        shared_special_modules = {}

         # ====== 阶段二：Mid-Deep 解耦注意力替换 ======
        for i in range(self.layer0, self.end_layer+1):
            orig_block = self.blocks[i]
            
            # --- 1. 替换 Attention ---
            decoupled_attn = PromptAttention(
                dim=self.embed_dim,
                num_heads=self.num_heads,
                num_special=self.num_special_tokens,
                num_latent=self.num_latent_tokens,
                use_special_qkv=use_special_qkv,
                use_special_proj=use_special_proj,
            )
            decoupled_attn.qkv.weight.data = orig_block.attn.qkv.weight.data.clone()
            decoupled_attn.qkv.bias.data = orig_block.attn.qkv.bias.data.clone()
            decoupled_attn.proj.weight.data = orig_block.attn.proj.weight.data.clone()
            decoupled_attn.proj.bias.data = orig_block.attn.proj.bias.data.clone()
                
            dim = self.embed_dim
            decoupled_attn.special_q.weight.data = orig_block.attn.qkv.weight.data[:dim, :].clone()
            decoupled_attn.special_q.bias.data = orig_block.attn.qkv.bias.data[:dim].clone()

            # if use_special_proj:
            
            decoupled_attn.special_proj.bias.data = orig_block.attn.proj.bias.data.clone()
            decoupled_attn.special_proj.weight.data = orig_block.attn.proj.weight.data.clone()

            self.blocks[i].attn = decoupled_attn
            # # DINO/timm 架构中，前馈网络通常命名为 'mlp' 或 'ffn'
            self.blocks[i].mlp = AdaptedFFN(orig_block.mlp, self.num_special_tokens,self.embed_dim,use_special_ffn, self.num_latent_tokens)

    def forward(self, x):
        B = x.shape[0]
        x = self.prepare_tokens(x)

        out_tokens = []
        for idx, blk in enumerate(self.blocks):
            if self.normal_special is not None and idx ==self.layer0:
                normal_specials = self.normal_special.expand(B, -1, -1) + self.normal_special_pos
                latent_specials = self.latent_special.expand(B, -1, -1) + self.latent_special_pos
                x = torch.cat([latent_specials, normal_specials, x], dim=1)
            x = blk(x)
            if self.start_layer <= idx <= self.end_layer:
                out_tokens.append(x)
            if idx == self.end_layer:
                break
        return out_tokens
import torch
import torch.nn as nn
import torch.nn.functional as F

class PromptAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        proj_drop=0.3,
        num_special=8,
        num_latent=1,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.num_special = num_special
        self.num_latent = num_latent


        # 1. 冻结的 DINO 原生通道
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.special_q = nn.Linear(dim, dim, bias=qkv_bias)


    def forward(self, x):
        B, N, C = x.shape

        # 1. 物理切分输入序列
        special_x = x[:, :self.num_latent + self.num_special, :]
        patch_x = x[:, self.num_latent + self.num_special:, :]

        # 2. 各自进行 QKV 投影
        patch_qkv_fused = self.qkv(patch_x) 
        
        # =================================================================
        # 特殊 Token 处理区：原生特征 + LoRA 旁路
        # =================================================================
        # A. 特殊 Token 过原生通道，获取基础的 Q, K, V
        special_qkv_orig = self.qkv(special_x) 
        special_kv = special_qkv_orig[:, :, C:]      # 提取原生 K 和 V

        special_q_final = self.special_q(special_x) 

        # D. 将专属 Q 与原生的 K、V 重新拼接
        special_qkv_fused = torch.cat([special_q_final, special_kv], dim=-1)

        # 3. 拼接回来，恢复完整序列维度
        full_qkv = torch.cat([special_qkv_fused, patch_qkv_fused], dim=1)

        # 4. Reshape
        full_qkv = full_qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = full_qkv[0], full_qkv[1], full_qkv[2]

        # 5. 阻断掩码
        L = self.num_latent
        S = self.num_special
        
        attn_mask = torch.ones((N, N), dtype=torch.bool, device=x.device)
        # 1. C 和 P 不能 attend 到 L 和 N
        attn_mask[L+S:, :L+S] = False 
        # 2. N 不能 attend 到 L
        attn_mask[L:L+S, :L] = False
        # 3. L 不能 attend 到 P
        if L > 0:
            attn_mask[:L, L+S+1:] = False

        # 6. 执行注意力
        x_attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=0.0
        )
        x_mixed = x_attn.transpose(1, 2).reshape(B, N, C)

        # 7. Proj 投影分离
        special_x_mixed = x_mixed[:, :self.num_latent + self.num_special, :]
        patch_x_mixed = x_mixed[:, self.num_latent + self.num_special:, :]

        out_patch = self.proj(patch_x_mixed)
        out_special = self.proj(special_x_mixed)
        out = torch.cat([out_special, out_patch], dim=1)
        return out, None
    

class AdaptedFFN(nn.Module):
    def __init__(self, orig_mlp, num_special, embed_dim, num_latent=1):
        super().__init__()
        self.orig_mlp = orig_mlp 
        self.num_special = num_special
        self.num_latent = num_latent
        self.use_special_ffn = use_special_ffn

    def forward(self, x):
        special_x = x[:, :self.num_latent + self.num_special, :]
        patch_x = x[:, self.num_latent + self.num_special:, :]

        out_patch = self.orig_mlp(patch_x)
        out_special = self.orig_mlp(special_x)  
            
        out_new = torch.cat([out_special, out_patch], dim=1)
        return out_new


class Aggregation_Token(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.fc = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, token_list,y=None):
        # tokens: [B, L, P, C]
        tokens = torch.stack(token_list, dim=1)
        fused_mean = tokens.mean(dim=1)
        fused = self.fc(self.norm(fused_mean)) + fused_mean
        return fused