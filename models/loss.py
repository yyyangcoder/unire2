import math
import torch
import torch.nn.functional as F
from functools import partial

def unified_res_loss(en_list, de_list, fused_en, injected_en, inject_mask, lambda_triplet=0.2, y=3.0):
    """
    混合尺度的尺度不变三元组损失 (Hybrid-Scale Scale-Invariant Triplet Loss)
    en_list, de_list: 多尺度的正常/重建特征列表 [B, C, H, W]
    fused_en: 融合后的干净主干特征 [B, N, C] (z_norm)
    injected_en: 融合后的注入异常特征 [B, N, C] (z_ano)
    inject_mask: 注入掩码 [B, N] (0为正常, 1为注入异常)
    """
    loss_clean_total = 0.0
    loss_inj_total = 0.0
    weight_inj = inject_mask.detach().float().clamp(0.0, 1.0) # [B, N]
    weight_clean = 1.0 - weight_inj
    
    sum_inj = weight_inj.sum().clamp_min(1.0)
    sum_clean = weight_clean.sum().clamp_min(1.0)

    for en, de in zip(en_list, de_list):
        B, C, H, W = en.shape
        N = H * W
        
        en_flat = en.detach().view(B, C, N)
        de_flat = de.view(B, C, N)
        
        dist_norm = 1.0 - F.cosine_similarity(de_flat, en_flat, dim=1) 
        
        # 自适应难样本挖掘 (正常区域)
        with torch.no_grad():
            clean_dist_sum = (dist_norm * weight_clean).sum()
            mean_clean_dist = clean_dist_sum / sum_clean
            factor = (dist_norm / (mean_clean_dist + 1e-5)) ** y
            
        loss_clean_total += (dist_norm * factor * weight_clean).sum() / sum_clean
        loss_inj_total += (dist_norm * weight_inj).sum() / sum_inj

    num_layers = len(en_list)
    loss_clean_total /= num_layers
    loss_inj_total /= num_layers
    
    # ==========================================
    # 2. 注入异常区域：单尺度的尺度不变三元组边界推演
    # ==========================================
    # 这与编码器 self.fuse_feature 的数学逻辑完美对称
    fused_de_2d = torch.stack(de_list, dim=0).mean(dim=0) # [B, C, H, W]
    B, C, H, W = fused_de_2d.shape
    fused_de = fused_de_2d.view(B, C, N).transpose(1, 2)  # [B, N, C]
    
    # 分别计算预测特征与“真正常”和“伪异常”的相似度
    sim_norm_fused = F.cosine_similarity(fused_de, fused_en.detach(), dim=-1) # [B, N]
    sim_ano_fused = F.cosine_similarity(fused_de, injected_en.detach(), dim=-1) # [B, N]
    
    with torch.no_grad():
        # 计算基准相似度和距离
        sim_base = F.cosine_similarity(injected_en.detach(), fused_en.detach(), dim=-1) # [B, N]
        dist_base = (1.0 - sim_base).clamp(min=1e-3)
        
        # 纯粹动态 Margin：强制要求至少推开原有距离的 50%
        margin_ratio = 0.5 
        dynamic_margin = margin_ratio * dist_base

    # 计算绝对违背量
    triplet_violation = sim_ano_fused - sim_norm_fused + dynamic_margin
    
    # 尺度归一化惩罚：让宏观逻辑异常和微观纹理异常受到平等的排斥力
    loss_triplet_pixel = F.softplus(triplet_violation) / dist_base
    
    # 仅在注入异常的像素上计算推演损失
    loss_triplet_total = (loss_triplet_pixel * weight_inj).sum() / sum_inj
    
    # 组合损失
    loss_total = loss_clean_total + lambda_triplet * (loss_inj_total + loss_triplet_total)
    
    return loss_total, loss_clean_total, loss_triplet_total

def loss_inj(inject_mask, de, en):
    inject_weight = inject_mask.detach().float().clamp(0.0, 1.0)
    sum_mask = inject_weight.sum().clamp_min(1.0)
            
    loss_inj_sm = 0.0
    for f_en, f_de in zip(en, de):
        cos_sim = F.cosine_similarity(f_en.detach(), f_de, dim=1) # [B, side, side]
        cos_sim = cos_sim.view(f_de.shape[0], -1) # [B, side*side]
        loss_inj_sm += ((1 - cos_sim) * inject_weight).sum() / sum_mask
            
    loss_inj_sm = loss_inj_sm / len(en)
    return loss_inj_sm

def compute_proto_regularization(fused_tokens, prototype, inject_mask, tau=15.0):
    F_norm = F.normalize(fused_tokens, p=2, dim=-1) # [B, N, C]
    proto_norm = F.normalize(prototype, p=2, dim=-1) # [B, K, C]
    
    sim = torch.bmm(F_norm, proto_norm.transpose(1, 2)) # [B, N, K]
    weights = F.softmax(sim * tau, dim=-1)          # [B, N, K]
    
    # 1. Proto Loss
    F_hat = torch.bmm(weights, prototype)           # [B, N, C]
    cos_sim = F.cosine_similarity(fused_tokens, F_hat, dim=-1) # [B, N]
    proto_dist = 1.0 - cos_sim # [B, N]
    
    normal_weight = 1.0 - inject_mask.detach().float().clamp(0.0, 1.0)
    loss_proto = (proto_dist * normal_weight).sum() / normal_weight.sum().clamp_min(1.0)
    return loss_proto
