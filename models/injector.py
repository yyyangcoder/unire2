

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import scipy.ndimage as ndimage
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering



def agglomerative_clustering(X: torch.Tensor, tau: float, distance_matrix=None, linkage: str = 'average') -> torch.Tensor:
    """Partition patches into clusters using cosine-distance agglomerative clustering.

    Args:
        X: (N, C) L2-normalized patch features.
        tau: similarity threshold (clusters are split below 1 - tau distance).
        distance_matrix: optional precomputed distance matrix.
        linkage: linkage criterion for agglomerative clustering.

    Returns:
        (N,) integer cluster labels.
    """
    if distance_matrix is None:
        S = (X @ X.T).clamp(-1, 1)
        D = (1.0 - S).cpu().numpy()
    else:
        D = distance_matrix
        
    ac = AgglomerativeClustering(
        n_clusters=None, metric='precomputed',
        linkage=linkage, distance_threshold=float(1.0 - tau),
    )
    labels = ac.fit_predict(D)
    return torch.from_numpy(labels).long().to(X.device)


def compute_cluster_prototypes(X: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """Compute an L2-normalized prototype for each cluster.

    Args:
        X: (N, C) patch features.
        labels: (N,) integer cluster assignments.
        K: number of clusters.

    Returns:
        (K, C) L2-normalized prototypes.
    """
    protos = []
    for k in range(K):
        idx = (labels == k)
        mu = X[idx].mean(dim=0) if idx.any() else torch.randn_like(X[0])
        protos.append(F.normalize(mu, p=2, dim=0).unsqueeze(0))
    return torch.cat(protos, dim=0)


def generate_stochastic_cluster_labels(features_batch, device):
    """
    动态随机聚类 (Stochastic Clustering Augmentation)
    为批次内的每张图像动态生成不同粒度的聚类组件标签，作为结构化数据增强。
    
    Args:
        features_batch (torch.Tensor): 形状为 [B, N, C] 的特征张量 (已经过预处理/归一化)
        device (torch.device): 目标设备
        
    Returns:
        torch.Tensor: 形状为 [B, N] 的聚类标签
    """
    B = features_batch.shape[0]
    cluster_labels_list = []
    
    # 【提炼到循环外】：只计算一次空间网格和空间距离矩阵
    patch_hw = int(math.sqrt(features_batch.shape[1]))

    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0, 1, patch_hw, device=device),
        torch.linspace(0, 1, patch_hw, device=device),
        indexing='ij'
    )
    pos_grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2) 
    D_spa = torch.cdist(pos_grid, pos_grid, p=2) # [N, N]

    for i in range(B):
        dynamic_tau = torch.empty(1).uniform_(0.4, 0.5).item()
        
        features_to_cluster=features_batch[i]

        feat_2d = features_to_cluster.transpose(0, 1).reshape(1, -1, patch_hw, patch_hw) # [1, C, H, W]
        feat_2d = F.avg_pool2d(feat_2d, kernel_size=3, stride=1, padding=1)
        features_to_cluster = feat_2d.reshape(1, -1, patch_hw * patch_hw).transpose(1, 2)[0] # [N, C]

        features_to_cluster = F.normalize(features_to_cluster, p=2, dim=-1)
        
        sem_sim = (features_to_cluster @ features_to_cluster.T).clamp(-1, 1)
        D_sem = 1.0 - sem_sim
        
        # 3. 融合距离
        D_total = (D_sem + 0.1 * D_spa).cpu().numpy()
        
        labels_i = agglomerative_clustering(
            features_to_cluster, tau=dynamic_tau, distance_matrix=D_total
        )
        
        cluster_labels_list.append(labels_i.long())
        
    # 拼接并放回对应设备 [B, N]
    cluster_labels = torch.stack(cluster_labels_list).to(device)
    
    return cluster_labels

class AL_Injector(nn.Module):
    """
    阶段 2：空间结构与语义融合 (纯聚类驱动版)
    - 抛弃 INP norms 和 Q 映射
    - 接收外部传入的 cluster_labels [B, N] 作为组件划分依据
    - 基于真实 Patch 采样进行组件替换 (Neighbor Fill & Random Paste)
    """
    def __init__(self, dim, num_special=6):
        super().__init__()
        self.num_special = num_special
        self.dim = dim

    def _generate_smooth_mask(self, H, W, device):
        # 类似柏林噪声的低分辨率插值，用于圈定异常注入的软掩码区域
        # if torch.rand(1) < 0.5:
        #     low_res_h, low_res_w = H // 4, W // 4
        # else:
        #     low_res_h, low_res_w = (H // 8, W // 2) if torch.rand(1) < 0.5 else (H // 2, W // 8)
        # low_res_h, low_res_w = max(2, low_res_h), max(2, low_res_w)
        
        low_res_h = torch.randint(2, 4, (1,)).item()
        low_res_w = torch.randint(2, 4, (1,)).item()

        noise = torch.rand(1, 1, low_res_h, low_res_w, device=device)
        smooth_noise = F.interpolate(noise, size=(H, W), mode='bicubic', align_corners=False).squeeze()
        return smooth_noise.flatten() # [N]
    
    def _apply_appearance_injection(self, i, x_mixed, other_feats, labels_i, inject_type_map):
        """
        外观类异常注入 (如颜色、噪声、外部 Patch 覆盖)
        返回: (目标索引, 篡改后的初稿特征, 用于判断阈值的 Alpha)
        """
        B, N, C = x_mixed.shape
        H = W = int(math.sqrt(N))
        
        # [步骤 1]: 生成平滑噪声掩码并确定注入位置与混合权重 Alpha 使用默认参数
        smooth_mask = self._generate_smooth_mask(H, W, x_mixed.device)
        threshold = torch.quantile(smooth_mask, 0.25)
        alpha_blend = torch.clamp((smooth_mask - threshold) * 5.0, min=0.0, max=0.75)
                
        inject_indices = torch.nonzero(alpha_blend > 0.1).squeeze(-1)
        
        # [步骤 2]: 过滤掉已经注入过异常的区域，防止重叠篡改
        current_occupied = (inject_type_map[i] != 0)
        inject_indices = inject_indices[~current_occupied[inject_indices]]
        if len(inject_indices) == 0: 
            return None,None,None
        
        orig_patch_feats = x_mixed[i, inject_indices]
                
        # [步骤 3]: 随机选择外观异常策略
        mode = 'mixed'
        if mode == 'mixed':
            ratios = [0.1, 0.2, 0.7]
            ratios = [r / sum(ratios) for r in ratios]
            prob = torch.rand(1).item()
            if prob < ratios[0]: mode = 'shift'
            elif prob < ratios[0] + ratios[1]: mode = 'noise'
            else: mode = 'cross'
            
        if mode == 'shift':
            # 1. 解析当前的 2D 坐标
            inject_y = inject_indices // W
            inject_x = inject_indices % W
            
            # 2. 计算当前掩码的 Bounding Box
            min_y, max_y = inject_y.min().item(), inject_y.max().item()
            min_x, max_x = inject_x.min().item(), inject_x.max().item()
            
            # 3. 定义必须满足的最小偏移量 (避免重叠)
            min_shift = max(2, H // 8)
            
            # 4. 计算不越界的绝对允许范围
            allow_dy_min = -min_y
            allow_dy_max = (H - 1) - max_y
            allow_dx_min = -min_x
            allow_dx_max = (W - 1) - max_x
            
            # 5. 寻找满足 "安全不越界" 且 "偏移量足够大" 的候选集
            valid_dy = [dy for dy in range(allow_dy_min, allow_dy_max + 1) if abs(dy) >= min_shift]
            valid_dx = [dx for dx in range(allow_dx_min, allow_dx_max + 1) if abs(dx) >= min_shift]
            
            dy = valid_dy[torch.randint(0, len(valid_dy), (1,)).item()] if valid_dy else 0
            dx = valid_dx[torch.randint(0, len(valid_dx), (1,)).item()] if valid_dx else 0

            # 7. 执行绝对安全的刚体平移 (无需 wrap, 无需 clamp)
            src_y = inject_y + dy
            src_x = inject_x + dx
            src_indices = src_y * W + src_x
            absolute_anomaly = x_mixed[i, src_indices]
            
        elif mode == 'noise':
            orig_patch_norms = torch.norm(orig_patch_feats, p=2, dim=-1, keepdim=True)
            noise = F.normalize(torch.randn_like(orig_patch_feats), p=2, dim=-1)
            absolute_anomaly = noise * orig_patch_norms
        else: # cross
            rand_idx = torch.randperm(N)[:len(inject_indices)].to(x_mixed.device)
            absolute_anomaly = other_feats[rand_idx]
        
        # [步骤 4]: 执行特征融合 (Alpha Blending)，交还主函数处理对齐
        alphas = alpha_blend[inject_indices].unsqueeze(-1)
        interpolated = (1.0 - alphas) * orig_patch_feats + alphas * absolute_anomaly
        
        # 将结果交还给主函数处理
        return inject_indices, interpolated, alpha_blend[inject_indices]
    
    def _blur_binary_mask(self, mask_1d, H, W, max_alpha=0.85, kernel_size=5):
        mask_2d = mask_1d.float().view(1, 1, H, W)
        alpha = F.avg_pool2d(mask_2d, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        alpha = alpha / alpha.max().clamp_min(1e-6)
        alpha = alpha.clamp(0.0, 1.0) * max_alpha
        return alpha.view(-1)
    
    def _apply_local_macro_injection(self, i, x_mixed, labels_i, inject_type_map):
        """
        结构宏观异常注入 (局部纹理平移、拼贴)
        返回: (目标索引, 篡改后的初稿特征, 用于判断阈值的 Alpha)
        """

        B, N, C = x_mixed.shape
        H = W = int(math.sqrt(N))
        # [步骤 1]: 确定注入掩码。采用 Semantic Local Smooth Patch 策略
        unique_clusters, cluster_counts = torch.unique(labels_i, return_counts=True)
        min_cluster_area = max(4, int(N * 0.01))
        valid_k_mask = (cluster_counts >= min_cluster_area) & (cluster_counts < N * 0.4)
        valid_clusters = unique_clusters[valid_k_mask]
        
        if len(valid_clusters) == 0:
            return None, None, None
            
        chosen_k = valid_clusters[torch.randint(0, len(valid_clusters), (1,)).item()].item()
        
        # 2. 转换到 2D 空间
        mask_1d = (labels_i == chosen_k)
        mask_2d = mask_1d.view(H, W).cpu().numpy()
        
        # 3. 寻找连通域 (4连通)
        labeled_array, num_features = ndimage.label(
            mask_2d, structure=ndimage.generate_binary_structure(2, 1)
        )
        
        if num_features == 0:
            return None, None, None
            
        # 4. 计算连通域面积，并筛选候选连通域
        sizes = ndimage.sum(mask_2d, labeled_array, range(1, num_features + 1))
        min_comp_area = max(4, int(N * 0.05))
        max_comp_area = int(N * 0.70) # 从 0.5 提升至 0.7，允许选中更大的组件
        
        valid_comp_indices = [
            idx for idx, area in enumerate(sizes)
            if min_comp_area <= area <= max_comp_area
        ]
        
        if len(valid_comp_indices) == 0:
            return None, None, None
            
        # 5. 从候选连通域中按 sqrt(area) 加权采样
        valid_areas = torch.tensor([sizes[idx] for idx in valid_comp_indices], dtype=torch.float32)
        weights = torch.sqrt(valid_areas)
        chosen_idx = torch.multinomial(weights / weights.sum(), 1).item()
        chosen_component_id = valid_comp_indices[chosen_idx] + 1
        
        # 6. 在选中的语义连通域内部生成局部平滑子块
        semantic_component_mask = torch.from_numpy(labeled_array == chosen_component_id).to(x_mixed.device)
        semantic_flat = semantic_component_mask.reshape(-1)
        semantic_flat_indices = torch.nonzero(semantic_flat).squeeze(-1)
        
        # 1. 绝对面积约束 (调整：提升面积占比)
        min_target_area = max(16, int(N * 0.05))
        max_target_area = int(N * 0.75)
        target_area = torch.randint(min_target_area, max_target_area + 1, (1,)).item()
        
        # 实际面积取连通域总大小和目标大小的最小值 (小了全覆盖，大了截断)
        actual_area = min(target_area, len(semantic_flat_indices))
        
        # 2. 寻找连通域的内部边界点 (这些点 100% 和其他类有接触)
        semantic_2d = semantic_component_mask.float().view(1, 1, H, W)
        eroded = -F.max_pool2d(-semantic_2d, kernel_size=3, stride=1, padding=1)
        inner_border_mask = (semantic_2d > 0.5) & (eroded < 0.5)
        border_indices = torch.nonzero(inner_border_mask.reshape(-1)).squeeze(-1)
        
        if len(border_indices) == 0:
            border_indices = semantic_flat_indices # Fallback
            
        # 3. 从边界点中随机挑一个，作为“咬痕”或“消失”的起点
        seed_idx = border_indices[torch.randint(0, len(border_indices), (1,)).item()]
        seed_y, seed_x = seed_idx // W, seed_idx % W
        
        # 4. 计算连通域内所有点到起点的距离，并融合柏林噪声
        y, x = semantic_flat_indices // W, semantic_flat_indices % W
        dist = torch.sqrt((y.float() - seed_y)**2 + (x.float() - seed_x)**2)
        dist_norm = dist / (dist.max() + 1e-5)
        
        smooth_mask = self._generate_smooth_mask(H, W, x_mixed.device)
        noise = smooth_mask[semantic_flat_indices]
        
        # 距离越近权重越高，噪声用于打破完美圆形，形成锯齿边缘
        weight = -dist_norm + 0.5 * noise 
        
        # 5. 取权重最高的 actual_area 个点作为异常核心
        _, topk_idx = torch.topk(weight, actual_area)
        core_indices = semantic_flat_indices[topk_idx]
        
        # 提前过滤已被篡改区域，保证后续的 alpha 生成不受被过滤部分的影响
        current_occupied = (inject_type_map[i] != 0)
        core_indices = core_indices[~current_occupied[core_indices]]
        if len(core_indices) == 0:
            return None, None, None
            
        local_core_mask = torch.zeros(N, device=x_mixed.device, dtype=torch.bool)
        local_core_mask[core_indices] = True
        
        # 6. 对生成的核进行边缘平滑 (羽化)，生成 alpha_blend_full 和 blend_indices
        alpha_blend_full = self._blur_binary_mask(local_core_mask.float(), H, W)
        
        # 严格限制在选中语义块的膨胀范围内
        semantic_2d = semantic_component_mask.float().view(1, 1, H, W)
        support_mask_2d = F.max_pool2d(semantic_2d, kernel_size=5, stride=1, padding=2)
        support_mask_flat = support_mask_2d.reshape(-1)
        
        alpha_blend_full = alpha_blend_full * support_mask_flat
        # 标签只在原语义连通域内部生成，避免污染相邻语义区域
        alpha_label_full = alpha_blend_full * semantic_flat.float()
        blend_indices = torch.nonzero(alpha_blend_full > 0.05).squeeze(-1)
        
        # 7. 对混合区域也进行已被篡改区域过滤
        blend_indices = blend_indices[~current_occupied[blend_indices]]
        
        if len(blend_indices) == 0: 
            return None,None,None
            
        # [步骤 2.5]: 提前确定融合模式，避免计算不必要的分支特征
        ratios = [0.3, 0.4, 0.3]
        ratios = [r / sum(ratios) for r in ratios]
        prob = torch.rand(1).item()
        if prob < ratios[0]: mode = 'bg_replace'
        elif prob < ratios[0] + ratios[1]: mode = 'paste'
        else: mode = 'cutpaste'
            
        do_bg_replace = (mode in ['bg_replace', 'cutpaste'])
        do_paste = (mode in ['paste', 'cutpaste'])
        
        local_bg_fill_feats = None
        transformed_alpha_flat = None
        valid_t_idx = None
        t_feats = None
        
        if do_bg_replace:
            # 异常核稍微膨胀一圈，就能立刻摸到接触的外部类
            mask_2d = local_core_mask.float().view(1, 1, H, W)
            dilated = F.max_pool2d(mask_2d, kernel_size=3, stride=1, padding=1)
            border_mask = (dilated - mask_2d) > 0.5
            border_indices_out = torch.nonzero(border_mask.reshape(-1)).squeeze(-1)
            
            valid_neighbors = labels_i[border_indices_out]
            # 排除自身的类 (chosen_k)，剩下的就是真正的外部接触类！
            valid_neighbors = valid_neighbors[valid_neighbors != chosen_k]
            
            local_bg_k = None
            if len(valid_neighbors) > 0:
                local_bg_k = torch.mode(valid_neighbors).values.item()

            if local_bg_k is None: 
                if not do_paste: return None,None,None
                else: do_bg_replace = False  # 降级为仅保留变换物体覆盖
            else:
                # [步骤 4]: 获取一块背景，并进行取模平铺 (Tiling & Cropping)
                bg_mask_2d = (labels_i == local_bg_k).view(1, 1, H, W).float()
                found_k = 4
                start_y, start_x = 0, 0
                
                # 根据异常区域面积自适应确定最大背景块尺度
                r = 0.8  # 尺度比例系数
                k_min, k_max = 4, 16
                target_k = int(round(math.sqrt(len(blend_indices)) * r))
                target_k = max(k_min, min(target_k, k_max))
                
                # 寻找包含背景的方块，从自适应的 target_k 向下递减搜索
                search_ks = list(range(target_k, k_min - 1, -2))
                if k_min not in search_ks:
                    search_ks.append(k_min)

                for k in search_ks:
                    pooled = F.avg_pool2d(bg_mask_2d, kernel_size=k, stride=1).view(H - k + 1, W - k + 1)
                    # 不需要 100% 纯净，只要区域内有 80% 以上是背景即可
                    valid_starts = torch.nonzero(pooled >= 0.8)
                    if len(valid_starts) > 0:
                        idx = valid_starts[torch.randint(0, len(valid_starts), (1,)).item()]
                        start_y, start_x = idx[0].item(), idx[1].item()
                        found_k = k
                        break
                else:
                    # 保底策略：只要区域起点属于背景即可，强制方块大小为 k_min
                    valid_starts = torch.nonzero(bg_mask_2d[0, 0, :H-k_min+1, :W-k_min+1] > 0)
                    if len(valid_starts) > 0:
                        idx = valid_starts[torch.randint(0, len(valid_starts), (1,)).item()]
                        start_y, start_x = idx[0].item(), idx[1].item()
                    found_k = k_min

                # 获取目标填充区域的坐标
                blend_y, blend_x = blend_indices // W, blend_indices % W
                
                # 核心魔法：(相对坐标 % 块大小) 完美实现无缝平铺与裁剪
                src_y = start_y + ((blend_y - blend_y.min()) % found_k)
                src_x = start_x + ((blend_x - blend_x.min()) % found_k)
                src_indices = src_y * W + src_x
                
                local_bg_fill_feats = x_mixed[i, src_indices].clone()

        if do_paste:
            # [步骤 5]: 为结构异常准备刚体变换（仅平移）
            shift_y = torch.randint(-H//4, H//4 + 1, (1,)).item()
            shift_x = torch.randint(-W//4, W//4 + 1, (1,)).item()
            
            if shift_y == 0 and shift_x == 0: shift_y = 2 # 保底位移
            
            # 提取包含软过渡边界的坐标
            y, x = blend_indices // W, blend_indices % W
            
            # 获取异常主体的物理中心点作为平移参考，强制取整避免后续 .5 造成的 round-to-even 挤压空洞
            core_y, core_x = core_indices // W, core_indices % W
            center_y = torch.round((core_y.max() + core_y.min()) / 2.0)
            center_x = torch.round((core_x.max() + core_x.min()) / 2.0)
            
            # 将需要变换的坐标点群平移到中心点
            dy = y.float() - center_y
            dx = x.float() - center_x
                
            # 将点群移回原处，并加上统一的目标平移量
            dst_y = torch.round(dy + center_y + shift_y).long()
            dst_x = torch.round(dx + center_x + shift_x).long()
            
            # 计算安全的相交区域 (防越界)
            valid_mask = (dst_y >= 0) & (dst_y < H) & (dst_x >= 0) & (dst_x < W)
            
            # [步骤 6]: 剔除无效的变换（完全移出画布或剩余面积过小）
            min_valid_area = max(4, int(len(blend_indices) * 0.3))
            if valid_mask.sum().item() < min_valid_area:
                if not do_bg_replace: return None, None, None
                else: do_paste = False
            else:
                valid_src_idx = blend_indices[valid_mask]
                valid_dst_idx = dst_y[valid_mask] * W + dst_x[valid_mask]
                
                # 原始核心占地面积
                base_area = max(1, len(core_indices))
                
                # 当前粘贴的 valid_dst_idx 中，属于原始核心 core_indices 的数量
                core_mask = torch.isin(valid_src_idx, core_indices)
                translated_core_idx = valid_dst_idx[core_mask]
                overlap_count = torch.isin(translated_core_idx, core_indices).sum().float().item()
                
                if overlap_count / base_area > 0.8:
                    if not do_bg_replace: return None, None, None
                    else: do_paste = False  # 降级为仅底层背景替换
                else:
                    t_feats = x_mixed[i, valid_src_idx].clone()
                    transformed_alpha_flat = torch.zeros(N, device=x_mixed.device)
                    transformed_alpha_flat[valid_dst_idx] = alpha_blend_full[valid_src_idx]
                    
                    transformed_alpha_label_flat = torch.zeros(N, device=x_mixed.device)
                    transformed_alpha_label_flat[valid_dst_idx] = alpha_label_full[valid_src_idx]
                    
                    valid_t_idx = valid_dst_idx
        
        # [步骤 7]: 随机选择融合模式 (仅底层背景替换 / 仅保留变换物体覆盖 / 两者结合的 CutPaste)
        # 注意: 这里的 mode_prob 经过前置验证可能已被降级以保证注入成功率
        canvas_feats = x_mixed[i].clone()
        affected_mask = torch.zeros(N, device=x_mixed.device, dtype=torch.bool)
        effective_alphas_full = torch.zeros(N, device=x_mixed.device)

        alpha_orig = alpha_blend_full[blend_indices].unsqueeze(-1)
        alpha_label_orig = alpha_label_full[blend_indices]
        # 动作 A：擦除原位置 (填入背景)
        if do_bg_replace:
            canvas_feats[blend_indices] = (1.0 - alpha_orig) * canvas_feats[blend_indices] + alpha_orig * local_bg_fill_feats
            affected_mask[blend_indices] = True
            effective_alphas_full[blend_indices] = alpha_label_orig
            
        # 动作 B：在目标位置粘贴新物体
        if do_paste:
            alpha_t = transformed_alpha_flat[valid_t_idx].unsqueeze(-1)
            canvas_feats[valid_t_idx] = (1.0 - alpha_t) * canvas_feats[valid_t_idx] + alpha_t * t_feats
            affected_mask[valid_t_idx] = True
            # 使用 max 避免 CutPaste 模式下重叠区域的强烈异常标签被边缘弱 alpha 覆盖
            effective_alphas_full[valid_t_idx] = torch.max(
                effective_alphas_full[valid_t_idx], 
                transformed_alpha_label_flat[valid_t_idx]
            )
        affected_indices = torch.nonzero(affected_mask).squeeze(-1)
        affected_indices = affected_indices[~current_occupied[affected_indices]]
        if len(affected_indices) == 0: 
            return None,None,None
        
        # 整合 Macro 的实际 Alpha 影响值，用于后续统一判断
        effective_alphas = effective_alphas_full[affected_indices]
        
        return affected_indices, canvas_feats[affected_indices], effective_alphas

    def forward(self, x_mixed):
        """
        统一的前向传播方法，公共后处理逻辑集中在此。
        """

        B, N, C = x_mixed.shape
        H = W = int(math.sqrt(N))
        cluster_labels = generate_stochastic_cluster_labels(x_mixed)
        x_injected = x_mixed.clone()
        inject_type_map = torch.full((B, N), 0.0, device=x_mixed.device, dtype=torch.float32)
        
        for i in range(B):
            num_inject = 1 # torch.randint(1, 3, (1,)).item()
            
            labels_i = cluster_labels[i] 
            other_idx = (i + torch.randint(1, B, (1,)).item()) % B if B > 1 else i
            other_feats = x_mixed[other_idx].detach()

            unique_labels, counts = torch.unique(labels_i, return_counts=True)
            num_clusters = len(unique_labels)
            max_ratio = counts.max().item() / float(N)
            if num_clusters == 1:
                force_appearance = True
            elif num_clusters in [2, 3] and max_ratio > 0.90:
                force_appearance = True
            else:
                force_appearance = False
        
            for _ in range(num_inject):
                use_appearance = (torch.rand(1).item() < 0.75) or force_appearance
                    
                if use_appearance:
                    target_indices, new_feats, target_alphas = self._apply_appearance_injection(
                        i, x_mixed, other_feats, labels_i, inject_type_map
                    )
                     
                else:
                    target_indices, new_feats, target_alphas = self._apply_local_macro_injection(
                        i, x_mixed, labels_i, inject_type_map
                    )

                if target_indices is None:
                    continue
                orig_feats = x_mixed[i, target_indices]
                    
                delta = 1.0 - F.cosine_similarity(orig_feats, new_feats, dim=-1)
                epsilon = 1e-3
                blended_mask = (target_alphas > epsilon)
                blended_indices = target_indices[blended_mask]
                x_injected[i, blended_indices] = new_feats[blended_mask]
                valid_mask = (target_alphas > 0.01) & (delta > 0.01)
                if valid_mask.any():
                    valid_indices = target_indices[valid_mask]
                    
                    # 写入特征：将所有渐变过渡区和核心区的特征全部写入
                    x_injected[i, valid_indices] = new_feats[valid_mask]
                    delta_factor = torch.clamp(delta[valid_mask] * 5.0, 0.0, 1.0)
                    # 分配软标签 (Soft Label)
                    soft_labels = target_alphas[valid_mask] * delta_factor
                    inject_type_map[i, valid_indices] = soft_labels

        return x_injected, inject_type_map