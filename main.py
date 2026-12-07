import argparse
from datetime import datetime
import os
import warnings
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from torch.utils.data import ConcatDataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# from models.model_ab import AnoTokenDecoder, DynamicAnomalyInjector2

# from models.Injector import DynamicAnomalyInjector
from models.decoder import AnoTokenDecoder, ReconstructDecoder
from models.injector import AL_Injector
from models.model import UniRe2
from util import vit_encoder
from util.dataset import MVTecDataset, RealIADDataset, get_data_transforms, build_dataloaders, setup_dataset_args
from util.utils import evaluation_batch_cl, get_logger, setup_seed, setup_training_engine


warnings.filterwarnings("ignore")


def main(args):
    setup_seed(1)

    device = args.device if torch.cuda.is_available() else 'cpu'
    data_transform, gt_transform = get_data_transforms(args.input_size, args.crop_size)

    train_dataloader, test_data_list = build_dataloaders(args, data_transform, gt_transform)

    default_target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer = [[0, 1, 2, 3], [4, 5, 6, 7]]
    if 'v3' in args.encoder:
        from util import vit_encoder3
        from models.build_encoder3 import AD_Encoder as AD_Encoder3
        encoder = vit_encoder3.load(args.encoder, AD_Encoder3)
    else:
        from models.build_encoder2 import AD_Encoder as AD_Encoder2
        encoder = vit_encoder.load(args.encoder, AD_Encoder2)

    if 'small' in args.encoder:
        embed_dim, num_heads = 384, 6
    elif 'base' in args.encoder:
        embed_dim, num_heads = 768, 12
    elif 'large' in args.encoder:
        embed_dim, num_heads = 1024, 16
        default_target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise ValueError("Architecture not in small, base, large.")

    # 必须先确定 target_layers，再注入 special tokens，避免使用未定义的层配置。
    target_layers = args.target_layers if args.target_layers is not None else default_target_layers
    encoder.init_add(
        start_layer=target_layers[0],
        end_layer=target_layers[-1],
        num_special_tokens=args.INP_num,
        num_latent_tokens=1
    )

    # Ablation Configuration (Full baseline)

    injector = AL_Injector(dim=embed_dim, num_special=args.INP_num)
    at_decoder = AnoTokenDecoder(
        embed_dim=embed_dim,
    )

    decoder = ReconstructDecoder(
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_prototypes=args.INP_num,
    )
    model = UniRe2(
        encoder=encoder,
        at_decoder=at_decoder,
        decoder=decoder,
        injector=injector,
        fuse_layer=fuse_layer,
        target_layers=target_layers,
        remove_class_token=True,
        lambda_proto=args.lambda_proto,
        lambda_logic=args.lambda_logic,
        lambda_triplet=args.lambda_triplet,
    )
    model = model.to(device)


    if args.phase == 'train':
        model.train()
        model.encoder.freeze_and_trainable()

        trainable = nn.ModuleList([at_decoder, decoder])

        for m in trainable.modules():
            if getattr(m, 'is_protected', False):
                continue
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
        optimizer, lr_scheduler = setup_training_engine(
            model=model,
            total_epochs=args.total_epochs,
            iters_per_epoch=len(train_dataloader),
            warmup_iters=100,
        )
        all_trainable_params = [p for p in model.parameters() if p.requires_grad]

        total_steps_per_epoch = len(train_dataloader)
        total_steps = args.total_epochs * total_steps_per_epoch
        for epoch in range(args.total_epochs):
            epoch_losses = {}
            grad_list = []
            for idx, (img, _) in enumerate(tqdm(train_dataloader, ncols=80)):
                img = img.to(device)
                p = float(epoch * total_steps_per_epoch + idx) / total_steps

                _, _, loss_dict = model(img, p)
                loss = loss_dict['all']
                
                logic_info = loss_dict.pop('logic_info', None)
                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                optimizer.step()
                lr_scheduler.step()

                for k, v in loss_dict.items():
                    epoch_losses.setdefault(k, [])
                    epoch_losses[k].append(v.item() if torch.is_tensor(v) else v)

                grad_norm_value = float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)
                grad_list.append(grad_norm_value)

            if (epoch + 1) % 1 == 0:
                loss_strs = [f"{k}: {np.mean(v_list):.4f}" for k, v_list in epoch_losses.items()]
                loss_str_joined = " | ".join(loss_strs)
                logger.info(
                    (
                        f"Epoch [{epoch + 1}/{args.total_epochs}] | "
                        f"{loss_str_joined} | "
                        f"Grad: {np.mean(grad_list):.4f}"
                    )
                )
            if (epoch + 1) % 20 == 0:
                torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, 'model.pth'))

    elif args.phase == 'test':
        model.load_state_dict(torch.load(os.path.join(args.save_dir, args.save_name, 'model.pth')), strict=True)
        auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
        auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []
        model.eval()
        for item, test_data in zip(args.item_list, test_data_list):
            test_dataloader = torch.utils.data.DataLoader(
                test_data, batch_size=args.batch_size, shuffle=False, num_workers=4
            )
            results = evaluation_batch_cl(
                model,
                test_dataloader,
                device,
                max_ratio=0.01,
                resize_mask=256,
                vis_worst_k=3,
                save_dir=os.path.join(args.save_dir, args.save_name),
                item_name=item,
            )
            auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
            auroc_sp_list.append(auroc_sp)
            ap_sp_list.append(ap_sp)
            f1_sp_list.append(f1_sp)
            auroc_px_list.append(auroc_px)
            ap_px_list.append(ap_px)
            f1_px_list.append(f1_px)
            aupro_px_list.append(aupro_px)
            print_fn(
                '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                    item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px
                )
            )

        print_fn(
            'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)
            )
        )
    else:
        raise ValueError(f"Unsupported phase: {args.phase}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')

    parser.add_argument('--dataset', type=str, default=r'MVTec-AD') # 
    # MVTec-AD, MVTec-LOCO, VisA, MVTec-3D, Ped2, BrainMRI, RESC, LiverCT
    
    parser.add_argument('--data_path', type=str, default='./dataset')

    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default='unire2')
    parser.add_argument('--encoder', type=str, default='dinov2_vit_base_14')
    parser.add_argument('--phase', type=str, default='train')
    parser.add_argument('--input_size', type=int, default=448)
    parser.add_argument('--crop_size', type=int, default=392)
    parser.add_argument('--INP_num', type=int, default=6)

    parser.add_argument('--total_epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda:7', help='Device')
    parser.add_argument('--ablation_name', type=str, default='again', help="Ablation preset: full, only_app, only_macro, no_force_app, etc.")
    
    parser.add_argument(
        '--target_layers',
        nargs='+',
        type=int,
        default=None,
        help='Ablation: override default target layers (e.g., --target_layers 2 3 4 5)',
    )

    # ====== Anomaly Injection & Loss Ablation Parameters ======
    parser.add_argument('--lambda_proto', type=float, default=0.1, help="Weight for proto loss")
    parser.add_argument('--lambda_logic', type=float, default=0.1, help="Weight for logic KL divergence loss")
    parser.add_argument('--lambda_triplet', type=float, default=0.1, help="Weight for triplet loss")
    
    args = parser.parse_args() 
    args.save_name = (
        f"{args.save_name}_{args.ablation_name}_{args.dataset}"
        f"_enc={args.encoder}"
    )
    current_time = datetime.now().strftime("%m%d_%H")
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name), filename=f'log_{current_time}.txt')
    print_fn = logger.info

    setup_dataset_args(args)

    main(args)
