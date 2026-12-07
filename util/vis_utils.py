import os
import cv2
import numpy as np
import torch

def save_heatmap(data_tensor, save_path, crop_size, overlay_bg=None, colormap=cv2.COLORMAP_JET):
    side = int(np.sqrt(data_tensor.shape[0]))
    data = data_tensor.view(side, side).cpu().numpy()
    
    data_min, data_max = data.min(), data.max()
    if data_max > data_min:
        data_norm = (data - data_min) / (data_max - data_min + 1e-8)
    else:
        data_norm = np.zeros_like(data)
        
    data_resized = cv2.resize((data_norm * 255).astype(np.uint8), (crop_size, crop_size))
    heatmap = cv2.applyColorMap(data_resized, colormap)
    
    cv2.imwrite(save_path, heatmap)
    if overlay_bg is not None:
        overlay = cv2.addWeighted(overlay_bg, 0.5, heatmap, 0.5, 0)
        name, ext = os.path.splitext(save_path)
        cv2.imwrite(name + "_overlay" + ext, overlay)

def denormalize_img(img):
    std = np.array([0.229, 0.224, 0.225])
    mean = np.array([0.485, 0.456, 0.406])
    x = (((img.transpose(1, 2, 0) * std) + mean) * 255.).astype(np.uint8)
    return x

def visualize_blueprint_batch(bp_info, img_tensor, save_dir, prefix="", crop_size=392):
    os.makedirs(save_dir, exist_ok=True)
    
    # We just visualize the first image in the batch
    orig_img_cv = denormalize_img(img_tensor[0].cpu().numpy())
    orig_img_cv = cv2.cvtColor(orig_img_cv, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(save_dir, f"{prefix}0_original.jpg"), orig_img_cv)

    if 'blueprint_prob' in bp_info and 'attn_weights' in bp_info:
        bp_prob = bp_info['blueprint_prob'][0] 
        attn_weights = bp_info['attn_weights'][0] 
        teacher_prob = bp_info.get('teacher_prob', [None])[0]
        
        K = bp_prob.shape[-1]
        side = int(np.sqrt(bp_prob.shape[0]))
        
        for k in range(K):
            bp_k = cv2.resize((bp_prob[:, k].view(side, side).cpu().numpy() * 255).astype(np.uint8), (crop_size, crop_size))
            bp_k_color = cv2.applyColorMap(bp_k, cv2.COLORMAP_VIRIDIS)
            
            attn_k = cv2.resize((attn_weights[:, k].view(side, side).cpu().numpy() * 255).astype(np.uint8), (crop_size, crop_size))
            attn_k_color = cv2.applyColorMap(attn_k, cv2.COLORMAP_VIRIDIS)
            
            images_to_concat = [bp_k_color, attn_k_color]
            
            if teacher_prob is not None:
                teach_k = cv2.resize((teacher_prob[:, k].view(side, side).cpu().numpy() * 255).astype(np.uint8), (crop_size, crop_size))
                teach_k_color = cv2.applyColorMap(teach_k, cv2.COLORMAP_VIRIDIS)
                images_to_concat.append(teach_k_color)
                
            concat = np.concatenate(images_to_concat, axis=1)
            
            cv2.putText(concat, f"Student K={k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(concat, f"Attn K={k}", (crop_size + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            if teacher_prob is not None:
                cv2.putText(concat, f"Teacher K={k}", (2*crop_size + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
            cv2.imwrite(os.path.join(save_dir, f"{prefix}6_prototype_{k}_comparison.jpg"), concat)
