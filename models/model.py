import imp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from sklearn.cluster import KMeans
import math
from typing import List, Optional

from models.injector import generate_stochastic_cluster_labels
from models.loss import margin_loss_soft, compute_proto_regularization, compute_orthogonal_loss, global_cosine_hm_adaptive, unified_res_loss

class UniRe2(nn.Module):
    def __init__(
            self,
            encoder,
            at_decoder,
            decoder=None,
            injector=None,
            fuse_layer=[[0, 1, 2, 3], [4, 5, 6, 7]],
            remove_class_token=True,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],

            lambda_proto=0.1,
            lambda_logic=0.1,
            lambda_triplet=0.1,
    ) -> None:
        super().__init__()
        self.injector = injector
        self.encoder = encoder
        self.decoder = decoder
        self.at_decoder = at_decoder


        self.lambda_proto = lambda_proto
        self.lambda_logic = lambda_logic
        self.lambda_triplet = lambda_triplet

        self.fuse_layer_encoder = fuse_layer
        self.fuse_layer_decoder = fuse_layer
        self.remove_class_token = remove_class_token
        self.target_layers = target_layers
        self.num_special = self.encoder.num_special_tokens
        self.num_latent = getattr(self.encoder, 'num_latent_tokens', 0)
        self.num_registers = getattr(self.encoder, 'num_register_tokens', 0) 
        self.total_non_spatial = self.num_latent + self.num_special + 1 + self.num_registers
        self.decoder.fuse_layer_decoder = self.fuse_layer_decoder
        self.decoder.remove_class_token = self.remove_class_token
        self.decoder.total_non_spatial = self.total_non_spatial

    
    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def cal_anomaly_maps(self,fs_list, ft_list, out_size=224):

        a_map_list = []
        for i in range(len(ft_list)):
            fs = fs_list[i]
            ft = ft_list[i]
            a_map = 1 - F.cosine_similarity(fs, ft)
            # mse_map = torch.mean((fs-ft)**2, dim=1)
            # a_map = mse_map
            a_map = torch.unsqueeze(a_map, dim=1)
            a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)
            a_map_list.append(a_map)
        anomaly_map = torch.cat(a_map_list, dim=1).mean(dim=1, keepdim=True)
        return anomaly_map

    def get_pos(self,x):
        if not hasattr(self.encoder, 'pos_embed') or self.encoder.pos_embed is None:
            B_val, N_new, C_val = x.shape
            grid_new = int(math.sqrt(N_new))
            if grid_new * grid_new == N_new:
                device = x.device
                grid_h = torch.arange(grid_new, dtype=torch.float32, device=device)
                grid_w = torch.arange(grid_new, dtype=torch.float32, device=device)
                grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing='ij')
                
                pos_dim = C_val // 2
                omega = torch.arange(pos_dim // 2, dtype=torch.float32, device=device)
                omega = 1.0 / (10000.0 ** (omega / (pos_dim / 2.0)))
                
                out_h = torch.outer(grid_h.flatten(), omega)
                out_w = torch.outer(grid_w.flatten(), omega)
                
                pos_h = torch.cat([torch.sin(out_h), torch.cos(out_h)], dim=-1)
                pos_w = torch.cat([torch.sin(out_w), torch.cos(out_w)], dim=-1)
                
                pos_embed = torch.cat([pos_h, pos_w], dim=-1)
                return pos_embed.unsqueeze(0).expand(B_val, -1, -1)
            else:
                return torch.zeros_like(x)

        pos_embed_orig = self.encoder.pos_embed[:, 1:, :] # 形状: [1, N_orig, C]

        N_orig = pos_embed_orig.shape[1]
        
        B_val, N_new, C_val = x.shape

        if N_orig == N_new:
            pretrained_pos = pos_embed_orig.expand(B_val, -1, -1).to(x.device)
        else:
            grid_orig = int(math.sqrt(N_orig))
            grid_new = int(math.sqrt(N_new))
            
            pos_2d = pos_embed_orig.reshape(1, grid_orig, grid_orig, C_val).permute(0, 3, 1, 2)
            
            pos_2d_resized = F.interpolate(
                pos_2d, 
                size=(grid_new, grid_new), 
                mode='bicubic', 
                align_corners=True
            )
            
            pretrained_pos = pos_2d_resized.flatten(2).transpose(1, 2).expand(B_val, -1, -1).to(x.device)
       
        return pretrained_pos

    def forward(self, x, p=0.1):
        batch_size = x.shape[0]
        en_list = self.encoder(x)
        
        L = getattr(self.encoder, 'num_latent_tokens', 0)
        S = self.num_special
        
        logic_latent_list = [e[:, :L, :] for e in en_list]
        cls_list = [e[:, L + S:L + S + 1, :] for e in en_list]
        
        logic_latents = self.fuse_feature(logic_latent_list) # [B, L, C]
        global_cls = self.fuse_feature(cls_list) # [B, 1, C]

        prototype_list = [e[:, L:L + S, :] for e in en_list]
         
        side = int(math.sqrt(en_list[0].shape[1] - self.total_non_spatial))
        
        if self.remove_class_token:
            en_list = [e[:, self.total_non_spatial:, :] for e in en_list]
            
        fused_en = self.fuse_feature(en_list)
        pretrained_pos = self.get_pos(fused_en) 
        prototype = self.fuse_feature(prototype_list)
    

        if self.training :
            injected_en, inject_mask = self.injector(fused_en.detach())
        else:
            injected_en = fused_en
            inject_mask = torch.zeros(batch_size, en_list[0].shape[1], device=x.device)

        residual, logic_logits, logic_info = self.at_decoder(
            injected_en, prototype.detach(),
            context_tokens=logic_latents, global_cls=global_cls, pos_info=pretrained_pos
        )

        residual_detach = residual.detach()
        res_score = residual_detach.pow(2).mean(dim=-1, keepdim=True).sqrt()
        score_mean = res_score.mean(dim=1, keepdim=True)
        score_std = res_score.std(dim=1, keepdim=True).clamp_min(1e-6)

        z = (res_score - score_mean) / score_std
        
        res_gate = torch.sigmoid(self.at_decoder.res_gate_proj(z))

        res_de = res_gate * 0.1 * F.normalize(residual_detach, dim=-1)

        decoder_in = injected_en - res_de


        de = self.decoder(
            decoder_in, prototype, side,
            logic_prior=logic_logits 
        )
        
        en = [self.fuse_feature([en_list[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        if not self.remove_class_token:  
            en = [e[:, self.total_non_spatial:, :] for e in en]
        en = [e.permute(0, 2, 1).reshape([batch_size, -1, side, side]).contiguous() for e in en]
        if self.training:
            loss_sm, loss_clean, loss_triplet = unified_res_loss(
                en_list=en, 
                de_list=de, 
                fused_en=fused_en,         # [B, N, C] 融合的干净主干
                injected_en=injected_en,   # [B, N, C] 融合的注入异常
                inject_mask=inject_mask,   # [B, N]
                lambda_triplet=self.lambda_triplet
            )
            
            loss_proto = compute_proto_regularization(injected_en, prototype, inject_mask)
                
            loss_total = loss_sm + self.lambda_proto * loss_proto + loss_clean + loss_triplet
            
            loss_dict = {
                're': loss_sm,
                'loss_proto': loss_proto,
                'loss_clean': loss_clean,
                'loss_triplet': loss_triplet
            }

            with torch.no_grad():
                clean_sim = torch.bmm(F.normalize(fused_en, dim=-1), F.normalize(prototype.detach(), dim=-1).transpose(1, 2))
                teacher_logits = clean_sim * self.at_decoder.attn_scale 
    
            P_t = F.softmax(teacher_logits / 2, dim=-1)
            P_s = F.log_softmax(logic_logits / 2, dim=-1)
            loss_kl_all = F.kl_div(P_s, P_t, reduction='none').sum(dim=-1)
            
            inject_weight = inject_mask.detach().float().clamp(0.0, 1.0)
            w = 1.0 + 2.0 * inject_weight
            
            loss_logic = (loss_kl_all * w).sum() / w.sum().clamp_min(1.0) * 4

            loss_total = loss_total +self.lambda_logic* loss_logic 
            
            loss_dict.update({
                'logic_loss': loss_logic,
                'beta_gate': logic_info['beta_gate'] if logic_info is not None else 0.0,
            })
    
            loss_dict.update({
                'all': loss_total,
                'logic_info': logic_info
            })

            return [en,de], pred_mask, loss_dict
        else:

            return [en,de], pred_mask, logic_info
        