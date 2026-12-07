import random

from torchvision import transforms
from PIL import Image
import os
import torch
import glob
from torchvision.datasets import MNIST, CIFAR10, FashionMNIST, ImageFolder
import numpy as np
import torch.multiprocessing
import json

# import imgaug.augmenters as iaa
# from perlin import rand_perlin_2d_np

torch.multiprocessing.set_sharing_strategy('file_system')


def get_data_transforms(size, isize, mean_train=None, std_train=None):
    mean_train = [0.485, 0.456, 0.406] if mean_train is None else mean_train
    std_train = [0.229, 0.224, 0.225] if std_train is None else std_train
    data_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.CenterCrop(isize),
        transforms.Normalize(mean=mean_train,
                             std=std_train)])
    gt_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.CenterCrop(isize),
        transforms.ToTensor()])
    return data_transforms, gt_transforms

class MVTecDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform, gt_transform, phase):
        if phase == 'train':
            train_dir = os.path.join(root, 'train')
            if not os.path.exists(train_dir) and os.path.exists(os.path.join(root, 'Train')):
                train_dir = os.path.join(root, 'Train')
            self.img_path = train_dir
        else:
            test_dir = os.path.join(root, 'test')
            if not os.path.exists(test_dir) and os.path.exists(os.path.join(root, 'Test')):
                test_dir = os.path.join(root, 'Test')
            self.img_path = test_dir
        self.gt_path_merge = os.path.join(root, 'ground_truth_merge_mask')
        self.gt_path_std = os.path.join(root, 'ground_truth')
        self.transform = transform
        self.gt_transform = gt_transform
        self.root_dir = root
        # load dataset
        self.img_paths, self.gt_paths, self.labels, self.types = self.load_dataset()  # self.labels => good : 0, anomaly : 1
        self.cls_idx = 0

    def load_dataset(self):

        img_tot_paths = []
        gt_tot_paths = []
        tot_labels = []
        tot_types = []

        defect_types = os.listdir(self.img_path)

        # Detect Ped2 (UCSD dataset) case-insensitively in folder paths
        is_ped = 'Ped' in self.root_dir or 'ped' in self.root_dir
        if is_ped:
            test_clips = sorted([d for d in defect_types if not d.endswith('_gt') and os.path.isdir(os.path.join(self.img_path, d))])
            for clip in test_clips:
                img_paths = []
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff',
                            '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIF', '*.TIFF']:
                    img_paths.extend(glob.glob(os.path.join(self.img_path, clip, ext)))
                img_paths = sorted(list(set(img_paths)))
                
                gt_dir = os.path.join(self.img_path, clip + "_gt")
                gt_paths = []
                if os.path.isdir(gt_dir):
                    for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff',
                                '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIF', '*.TIFF']:
                        gt_paths.extend(glob.glob(os.path.join(gt_dir, ext)))
                gt_paths = sorted(list(set(gt_paths)))
                
                if len(gt_paths) == 0:
                    gt_paths = [0] * len(img_paths)
                elif len(gt_paths) != len(img_paths):
                    print(f"⚠️ Mismatched lengths for Ped2 clip {clip}: img={len(img_paths)}, gt={len(gt_paths)}")
                    if len(gt_paths) < len(img_paths):
                        gt_paths = list(gt_paths) + [0] * (len(img_paths) - len(gt_paths))
                    else:
                        gt_paths = list(gt_paths)[:len(img_paths)]
                
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(img_paths))
                tot_types.extend([clip] * len(img_paths))
        else:
            for defect_type in defect_types:
                # 检查是否存在图片子目录，如 'img', 'IMG', 'images', 'rgb', 'RGB'
                img_sub_dir = None
                for sub in ['img', 'IMG', 'images', 'Images', 'rgb', 'RGB']:
                    temp_sub = os.path.join(self.img_path, defect_type, sub)
                    if os.path.isdir(temp_sub):
                        img_sub_dir = temp_sub
                        break
                
                if img_sub_dir is not None:
                    search_dir = img_sub_dir
                else:
                    search_dir = os.path.join(self.img_path, defect_type)

                # 不区分大小写匹配常用后缀
                img_paths = []
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff',
                            '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIF', '*.TIFF']:
                    img_paths.extend(glob.glob(os.path.join(search_dir, ext)))
                img_paths = sorted(list(set(img_paths)))

                if defect_type.lower() == 'good':
                    img_tot_paths.extend(img_paths)
                    gt_tot_paths.extend([0] * len(img_paths))
                    tot_labels.extend([0] * len(img_paths))
                    tot_types.extend(['good'] * len(img_paths))
                else:
                    # 优先检测是否存在 gt/mask 相关的子目录（如医学数据集中的 label/label 目录）
                    gt_sub_dir = None
                    for sub in ['label', 'Label', 'labels', 'Labels', 'mask', 'Mask', 'masks', 'Masks', 'gt', 'GT']:
                        temp_sub = os.path.join(self.img_path, defect_type, sub)
                        if os.path.isdir(temp_sub):
                            gt_sub_dir = temp_sub
                            break
                    
                    gt_paths = []
                    if gt_sub_dir is not None:
                        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff',
                                    '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIF', '*.TIFF']:
                            gt_paths.extend(glob.glob(os.path.join(gt_sub_dir, ext)))
                        gt_paths = sorted(list(set(gt_paths)))
                    
                    if len(gt_paths) == 0:
                        # 检查是否为 MVTec-3D 格式，其 ground truth 存放在 test/defect_type/gt 目录下
                        gt_dir_sibling = os.path.join(self.img_path, defect_type, 'gt')
                        if os.path.exists(gt_dir_sibling):
                            gt_paths = glob.glob(gt_dir_sibling + "/*.png")
                        else:
                            # 优先去 merged 目录找带有 _merge_mask 后缀的文件夹 (LOCO solver 格式)
                            gt_paths = glob.glob(os.path.join(self.gt_path_merge, defect_type + "_merge_mask") + "/*.png")
                        
                        # 如果找不到，尝试不带后缀的 merged 目录
                        if len(gt_paths) == 0:
                            gt_paths = glob.glob(os.path.join(self.gt_path_merge, defect_type) + "/*.png")
                            
                        # 如果这个 defect 在 merged 里依然不存在，则回退到官方原始的 ground_truth 目录
                        if len(gt_paths) == 0:
                            gt_dir_3d = os.path.join(self.gt_path_std, defect_type, 'gt')
                            if os.path.exists(gt_dir_3d):
                                gt_paths = glob.glob(gt_dir_3d + "/*.png")
                            else:
                                gt_paths = glob.glob(os.path.join(self.gt_path_std, defect_type) + "/*.png")
                        
                        gt_paths = sorted(gt_paths)

                    # 长度校验与自动安全降级对齐
                    if len(gt_paths) == 0:
                        gt_paths = [0] * len(img_paths)
                    elif len(img_paths) != len(gt_paths):
                        print(f"⚠️ Mismatched lengths for class {defect_type} in {self.img_path}!")
                        print(f"  - img_paths count: {len(img_paths)}, search_dir: {search_dir}")
                        print(f"  - gt_paths count: {len(gt_paths)}")
                        if len(gt_paths) < len(img_paths):
                            gt_paths = list(gt_paths) + [0] * (len(img_paths) - len(gt_paths))
                        else:
                            gt_paths = list(gt_paths)[:len(img_paths)]

                    img_tot_paths.extend(img_paths)
                    gt_tot_paths.extend(gt_paths)
                    tot_labels.extend([1] * len(img_paths))
                    tot_types.extend([defect_type] * len(img_paths))

        if len(img_tot_paths) != len(gt_tot_paths):
            print(f"❌ Critical Error: Total image paths ({len(img_tot_paths)}) does not match total gt paths ({len(gt_tot_paths)})!")
        assert len(img_tot_paths) == len(gt_tot_paths), "Something wrong with test and ground truth pair!"

        return np.array(img_tot_paths), np.array(gt_tot_paths), np.array(tot_labels), np.array(tot_types)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        
        # 兼容 gt 为 0 的正常样本，或者在 label 层面进行判定
        if gt == 0 or gt == '0' or (isinstance(gt, str) and gt.strip() == '0'):
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
            label = 0
        else:
            gt = Image.open(gt).convert('L')
            gt = self.gt_transform(gt)
            # 根据真实 mask 的最大值动态更新 label：若 mask 全为 0，则为正常帧 (label=0)；否则为异常帧 (label=1)
            # 这样能够完美修正因批量默认赋 label=1 导致的 metric 报错问题
            if gt.max() == 0:
                label = 0
            else:
                label = 1

        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"

        return img, gt, label, img_path


class RealIADDataset(torch.utils.data.Dataset):
    def __init__(self, root, category, transform, gt_transform, phase):
        self.img_path = os.path.join(root, 'realiad_1024', category)
        self.transform = transform
        self.gt_transform = gt_transform
        self.phase = phase

        json_path = os.path.join(root, 'realiad_jsons', 'realiad_jsons', category + '.json')
        with open(json_path) as file:
            class_json = file.read()
        class_json = json.loads(class_json)

        self.img_paths, self.gt_paths, self.labels, self.types = [], [], [], []

        data_set = class_json[phase]
        for sample in data_set:
            self.img_paths.append(os.path.join(root, 'realiad_1024', category, sample['image_path']))
            label = sample['anomaly_class'] != 'OK'
            if label:
                self.gt_paths.append(os.path.join(root, 'realiad_1024', category, sample['mask_path']))
            else:
                self.gt_paths.append(None)
            self.labels.append(label)
            self.types.append(sample['anomaly_class'])

        self.img_paths = np.array(self.img_paths)
        self.gt_paths = np.array(self.gt_paths)
        self.labels = np.array(self.labels)
        self.types = np.array(self.types)
        self.cls_idx = 0

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)

        if self.phase == 'train':
            return img, label

        if label == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(gt).convert('L')
            gt = self.gt_transform(gt)

        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"

        return img, gt, label, img_path


class MedicalMetaDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform, gt_transform, phase='test', obj_name=None):
        self.root = root
        self.transform = transform
        self.target_transform = gt_transform
        self.phase = phase

        self.data_all = []
        meta_path = os.path.join(self.root, 'meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found in {self.root}")
            
        with open(meta_path, 'r') as f:
            meta_info = json.load(f)
            
        meta_info = meta_info[phase]

        if obj_name is not None:
            self.cls_names = [obj_name] if isinstance(obj_name, str) else obj_name
        else:
            self.cls_names = list(meta_info.keys())

        for cls_name in self.cls_names:
            self.data_all.extend(meta_info[cls_name])
            
        self.length = len(self.data_all)

    def __len__(self):
        return self.length

    def get_cls_names(self):
        return self.cls_names

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, anomaly = data['img_path'], data['mask_path'], data['anomaly']
        
        img_pil = Image.open(os.path.join(self.root, img_path)).convert('RGB')
        img = self.transform(img_pil) if self.transform is not None else img_pil

        if self.phase == 'train':
            return img, anomaly
            
        if anomaly == 0 or mask_path == "":
            img_mask = Image.fromarray(np.zeros((img_pil.size[1], img_pil.size[0]), dtype=np.uint8), mode='L')
        else:
            img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
            img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
            
        img_mask = self.target_transform(img_mask) if self.target_transform is not None else img_mask
        
        return img, img_mask, anomaly, os.path.join(self.root, img_path)

def setup_dataset_args(args):
    """设置 args.item_list 等数据集相关的参数，并根据名字自动更新 data_path"""
    # 如果用户没有专门指定其他路径（即仍然是默认的 MVTec-AD 路径或空），则根据 dataset 名称自动更新
    is_default_path = getattr(args, 'data_path', None) is None or args.data_path.endswith('dataset')
    base_dir = r'./dataset'

    # Normalize dataset name case-insensitively
    ds_lower = args.dataset.lower()
    if ds_lower in ['mvtec-ad', 'mvtec_ad', 'mvtec ad']:
        args.dataset = 'MVTec-AD'
    elif ds_lower in ['mvtec-loco', 'mvtec_loco', 'mvtec loco']:
        args.dataset = 'MVTec-LOCO'
    elif ds_lower == 'visa':
        args.dataset = 'VisA'
    elif ds_lower in ['mvtec-3d', 'mvtec_3d', 'mvtec3d']:
        args.dataset = 'MVTec-3D'
    elif ds_lower == 'ped2':
        args.dataset = 'Ped2'
    elif ds_lower in ['brain', 'resc', 'liver', 'brainmri', 'liverct']:
        for opt in ['Brain', 'RESC', 'Liver', 'BrainMRI', 'LiverCT']:
            if opt.lower() == ds_lower:
                args.dataset = opt
                break

    if args.dataset == 'MVTec-AD':
        if is_default_path: args.data_path = os.path.join(base_dir, 'mvtec_anomaly_detection')
        args.item_list = [
            'carpet', 'grid', 'leather', 'tile', 'wood', 'bottle', 'cable', 'capsule',
            'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper',
        ]
    elif args.dataset == 'MVTec-LOCO':
        if is_default_path: args.data_path = os.path.join(base_dir, 'mvtec_loco_anomaly_detection')
        args.item_list = [
            'breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors'
        ]
    elif args.dataset == 'VisA':
        if is_default_path: args.data_path = os.path.join(base_dir, 'VisA_pytorch/1cls')
        args.item_list = [
            'candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
            'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum',
        ]
    elif args.dataset == 'MVTec-3D':
        if is_default_path:
            for folder_name in ['MVTec-3D', 'mvtec_3d_anomaly_detection', 'mvtec_ad_3d', 'mvtec-3d', 'mvtec3d']:
                temp_path = os.path.join(base_dir, folder_name)
                if os.path.exists(temp_path):
                    args.data_path = temp_path
                    break
            else:
                args.data_path = os.path.join(base_dir, 'MVTec-3D')
        args.item_list = [
            'bagel', 'cable_gland', 'carrot', 'cookie', 'dowel', 'foam', 
            'peach', 'potato', 'rope', 'tire'
        ]
    elif args.dataset == 'Ped2':
        if is_default_path: args.data_path = os.path.join(base_dir, 'videodata')
        args.item_list = ['Ped2']
    elif args.dataset in ['Brain', 'RESC', 'Liver', 'BrainMRI', 'LiverCT']:
        if args.dataset == 'BrainMRI':
            folder_name = 'Brain'
        elif args.dataset == 'LiverCT':
            folder_name = 'Liver'
        else:
            folder_name = args.dataset
        if is_default_path: args.data_path = os.path.join(base_dir, 'medical_datasets', folder_name)
        
        actual_folder_name = os.path.basename(os.path.normpath(args.data_path))
        args.data_path = os.path.abspath(os.path.join(args.data_path, '..'))
        args.item_list = [actual_folder_name]
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

def build_dataloaders(args, data_transform, gt_transform):
    """构建 train_dataloader 和 test_data_list"""
    from torch.utils.data import ConcatDataset
    from torchvision.datasets import ImageFolder
    if args.dataset in ['MVTec-AD', 'VisA', 'MVTec-3D', 'Ped2', 'MVTec-LOCO']:
        train_data_list = []
        test_data_list = []
        for i, item in enumerate(args.item_list):
            train_path = os.path.join(args.data_path, item, 'train')
            if not os.path.exists(train_path) and os.path.exists(os.path.join(args.data_path, item, 'Train')):
                train_path = os.path.join(args.data_path, item, 'Train')
            test_path = os.path.join(args.data_path, item)

            if args.dataset == 'MVTec-3D':
                is_valid_file = lambda path: 'rgb' in path and path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
                train_data = ImageFolder(root=train_path, transform=data_transform, is_valid_file=is_valid_file)
            else:
                train_data = ImageFolder(root=train_path, transform=data_transform)
            train_data.classes = item
            train_data.class_to_idx = {item: i}
            train_data.samples = [(sample[0], i) for sample in train_data.samples]
            test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
            train_data_list.append(train_data)
            test_data_list.append(test_data)

        train_data = ConcatDataset(train_data_list)
        train_dataloader = torch.utils.data.DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True
        )
    elif args.dataset == 'Real-IAD':
        train_data_list = []
        test_data_list = []
        for i, item in enumerate(args.item_list):
            train_data = RealIADDataset(
                root=args.data_path,
                category=item,
                transform=data_transform,
                gt_transform=gt_transform,
                phase='train',
            )
            train_data.classes = item
            train_data.class_to_idx = {item: i}
            test_data = RealIADDataset(
                root=args.data_path,
                category=item,
                transform=data_transform,
                gt_transform=gt_transform,
                phase="test",
            )
            train_data_list.append(train_data)
            test_data_list.append(test_data)

        train_data = ConcatDataset(train_data_list)
        train_dataloader = torch.utils.data.DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True
        )
    elif args.dataset in ['Brain', 'RESC', 'Liver', 'BrainMRI', 'HIS', 'RESC', 'LiverCT', 'ChestXray', 'OCT17']:
        if not os.path.exists(os.path.join(args.data_path, 'meta.json')):
            train_data_list = []
            test_data_list = []
            for i, item in enumerate(args.item_list):
                train_path = os.path.join(args.data_path, item, 'train')
                test_path = os.path.join(args.data_path, item)

                train_data = ImageFolder(root=train_path, transform=data_transform)
                train_data.classes = item
                train_data.class_to_idx = {item: i}
                train_data.samples = [(sample[0], i) for sample in train_data.samples]
                test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
                train_data_list.append(train_data)
                test_data_list.append(test_data)

            train_data = ConcatDataset(train_data_list)
            train_dataloader = torch.utils.data.DataLoader(
                train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True
            )
        else:
            train_data_list = []
            test_data_list = []
            for i, item in enumerate(args.item_list):
                train_data = MedicalMetaDataset(
                    root=args.data_path,
                    transform=data_transform,
                    gt_transform=gt_transform,
                    phase='train',
                    obj_name=item
                )
                test_data = MedicalMetaDataset(
                    root=args.data_path,
                    transform=data_transform,
                    gt_transform=gt_transform,
                    phase='test',
                    obj_name=item
                )
                train_data_list.append(train_data)
                test_data_list.append(test_data)

            train_data = ConcatDataset(train_data_list)
            train_dataloader = torch.utils.data.DataLoader(
                train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True
            )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
        
    return train_dataloader, test_data_list
