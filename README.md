# UniRe<sup>2</sup>: Unified Visual Anomaly Detection via Residual-Guided Reconstruction

Implementation of **UniRe<sup>2</sup>**, a visual anomaly detection framework combining dynamic anomaly injection with residual-guided reconstruction.

## Repository layout

```text
.
├── main.py                 # Training and evaluation entry point
├── models/                 # UniRe2, encoder adaptation, injector, decoders, losses
├── util/                   # Dataset loaders, backbone loading, evaluation
├── optimizers/             # StableAdamW optimizer
├── dinov2/                 # Bundled DINOv2 implementation
├── configs/                # Reference YAML files;
├── requirements.txt        # Unversioned dependency list
└── README.md
```

## Installation

```bash
conda create -n unire2 python=3.11 -y
conda activate unire2
pip install -r requirements.txt
```

## Data preparation

Download the datasets separately. With the default `--data_path ./dataset`, `setup_dataset_args()` in [`util/dataset.py`](util/dataset.py) selects the following paths:

| `--dataset` | Default dataset path | Loader notes |
| --- | --- | --- |
| `MVTec-AD` | `./dataset/mvtec_anomaly_detection` | All 15 categories |
| `MVTec-LOCO` | `./dataset/mvtec_loco_anomaly_detection` | All 5 categories |
| `VisA` | `./dataset/VisA_pytorch/1cls` | All 12 categories in a prepared MVTec-style layout |
| `MVTec-3D` | `./dataset/MVTec-3D` | All 10 categories; the training loader selects RGB images |
| `Ped2` | `./dataset/videodata` | Contains the `Ped2` directory |
| `BrainMRI` | `./dataset/medical_datasets/Brain` | Prepared medical dataset |
| `RESC` | `./dataset/medical_datasets/RESC` | Prepared medical dataset |
| `LiverCT` | `./dataset/medical_datasets/Liver` | Prepared medical dataset |

For MVTec AD, keep the category directories directly under the dataset root:

```text
dataset/
└── mvtec_anomaly_detection/
    ├── bottle/
    │   ├── train/
    │   │   └── good/
    │   ├── test/
    │   │   ├── good/
    │   │   └── broken_large/
    │   └── ground_truth/
    │       └── broken_large/
    └── ...                 # Remaining categories
```

## Model weights

### DINOv2 backbone weights

The default backbone is `dinov2_vit_base_14`. The loader in [`util/vit_encoder.py`](util/vit_encoder.py) is intended to download its foundation-model checkpoint on first use and cache it at:

```text
weights/dinov2_vitb14_pretrain.pth
```

### Trained UniRe2 checkpoints

Use the [Hugging Face model repository](https://huggingface.co/yyyang0/unire2) to obtain the checkpoint matching the dataset and model configuration.

Download the repository files to `./checkpoints` using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
pip install -U huggingface_hub
hf download yyyang0/unire2 --local-dir ./checkpoints
```

## Training

After preparing the full dataset, train one model jointly across the MVTec AD categories:

```bash
python main.py \
  --dataset MVTec-AD \
  --data_path ./dataset/mvtec_anomaly_detection \
  --phase train \
  --encoder dinov2_vit_base_14 \
  --device cuda:0 \
  --input_size 448 --crop_size 392 \
  --INP_num 6 \
  --total_epochs 40 --batch_size 8 \
  --lambda_proto 0.1 --lambda_logic 0.1 --lambda_triplet 0.1 \
  --save_dir ./saved_results --save_name unire2
```

## Evaluation

After training or placing a matching downloaded checkpoint in the expected directory, use the same dataset, architecture, preprocessing, and run-name arguments:

```bash
python main.py \
  --dataset MVTec-AD \
  --data_path ./dataset/mvtec_anomaly_detection \
  --phase test \
  --encoder dinov2_vit_base_14 \
  --device cuda:0 \
  --input_size 448 --crop_size 392 \
  --INP_num 6 --batch_size 8 \
  --save_dir ./saved_results --save_name unire2
```

