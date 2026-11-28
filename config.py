"""CFT configuration: global defaults and per-task hyperparameters.

Every run reads its task's entry in CFT_TASK_CONFIGS (lr, wd, label smoothing, batch size,
dropout, fine-tuned budget in % of backbone params). CLI flags in run_cft.py override them.
"""
import os
import random

import numpy as np
import torch

REPO = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    "model_name":        "google/vit-base-patch16-224-in21k",
    "image_size":        224,
    "patch_size":        16,
    # Data. Every dataset is a folder with "<image path> <label>" list files (VTAB-1k layout).
    "data_dir":          os.environ.get("CFT_DATA_DIR", os.path.join(REPO, "data", "vtab-1k")),
    "train_file":        "train800val200.txt",   # VTAB-1k: all 1000 train images (800 train + 200 val)
    "test_file":         "test.txt",
    "use_gpu_cache":     True,
    "num_epochs":        35,    # per-task hyperparameters are in the dicts below
    # Circuit discovery (EAP-IG)
    "cft_discovery_pct": 15,    # % of the train set used for discovery
    "cft_ig_steps":      6,
    "cft_batch_size":    32,
    "save_dir":          os.path.join(REPO, "results"),
    "seed":              42,
}

# Per-task CFT hyperparameters (paper). budget = % of backbone params fine-tuned.
_V = lambda lr, wd, ls, bs, budget, do: {  # noqa: E731
    "lr": lr, "wd": wd, "label_smoothing": ls, "batch_size": bs, "cft_budget": budget, "dropout": do}
CFT_TASK_CONFIGS = {
    # VTAB-1k
    "caltech101":           _V(3.0000e-4, 1.0000e-2, 0.1, 64, 17, 0.1000),
    "cifar":                _V(9.0000e-04, 1.0000e-2, 0.1, 128, 10, 0.1500),
    "clevr_count":          _V(3.0000e-4, 1.0000e-01, 0.1, 64, 17, 0.1500),
    "clevr_dist":           _V(5.9158e-04, 1.2181e-3, 0.1, 32, 17, 0.1431),
    "dmlab":                _V(4.8498e-04, 6.2891e-2, 0.0, 32, 17, 0.1000),
    "dtd":                  _V(4.6344e-04, 7.1145e-2, 0.0, 32, 12, 0.0000),
    "eurosat":              _V(1.0000e-3, 1.0000e-2, 0.1, 64, 17, 0.2000),
    "kitti":                _V(2.5000e-04, 3.0000e-2, 0.1, 64, 19, 0.1000),
    "oxford_iiit_pet":      _V(2.5000e-04, 1.0000e-2, 0.1, 64, 17, 0.0000),
    "patch_camelyon":       _V(5.0000e-04, 1.0000e-2, 0.1, 64, 17, 0.1000),
    "resisc45":             _V(5.0000e-04, 1.0000e-2, 0.1, 64, 17, 0.1000),
    "smallnorb_azi":        _V(2.8507e-4, 1.9234e-2, 0.0, 32, 19, 0.1082),
    "smallnorb_ele":        _V(6.0000e-04, 1.0000e-2, 0.0, 64, 17, 0.0000),
    "sun397":               _V(1.0000e-03, 3.0000e-2, 0.1, 128, 10, 0.0000),
    "svhn":                 _V(3.8384e-4, 4.1056e-2, 0.3, 16, 17, 0.0000),
    "oxford_flowers102":    _V(1.0000e-3, 1.0000e-2, 0.1, 64, 17, 0.0000),
    "diabetic_retinopathy": _V(5.0000e-4, 1.0000e-2, 0.1, 128, 10, 0.3000),
    "dsprites_loc":         _V(1.0000e-3, 1.0000e-2, 0.1, 64, 17, 0.1500),
    "dsprites_ori":         _V(6.0000e-04, 1.0000e-2, 0.1, 64, 17, 0.0500),
    # FGVC (ViT_FGVC_CFT notebook): AdamW, label smoothing 0.1, batch 64,
    # linear probe of the head before discovery (--pretrain-head), discovery on the full train set.
    "cub200":               _V(5e-4, 1e-2, 0.1, 64, 17, 0.10),
    "nabirds":              _V(3e-4, 1e-2, 0.1, 64, 17, 0.10),
    "oxford_flowers":       _V(1e-3, 1e-2, 0.1, 64, 17, 0.00),
    "stanford_dogs":        _V(3e-4, 1e-2, 0.1, 64, 10, 0.20),
    "stanford_cars":        _V(5e-4, 1e-2, 0.1, 64, 10, 0.15),
}

# CBIS-DDSM (binary benign/malignant, cropped lesions), per backbone. 5 epochs,
# cutout corruption, discovery on 4% of train (scripts/run_cbis.sh). Selected by binary F1 (malignant).
CBIS_CONFIGS = {
    "vit":  _V(3e-4, 1e-1, 0.3, 32, 7, 0.35),
    "dino": _V(4e-5, 1e-2, 0.2, 32, 12, 0.20),
    "swin": _V(3e-4, 1e-2, 0.1, 16, 19, 0.10),
}

# Gemma-3-4B-IT on CUB-200. Effective batch 32,
# discovery on 20% of train with 8 IG steps (scripts/run_gemma_cub.sh). No dropout or label smoothing.
GEMMA_CUB_CONFIG = _V(5e-5, 1e-2, 0.0, 32, 17, 0.0)

VTAB_TASKS = [
    "caltech101", "cifar", "dtd", "oxford_flowers102", "oxford_iiit_pet", "sun397", "svhn",  # natural
    "diabetic_retinopathy", "eurosat", "patch_camelyon", "resisc45",                         # specialized
    "clevr_count", "clevr_dist", "dmlab", "dsprites_loc", "dsprites_ori", "kitti",          # structured
    "smallnorb_azi", "smallnorb_ele",
]
FGVC_TASKS = ["cub200", "nabirds", "oxford_flowers", "stanford_dogs", "stanford_cars"]

# Supported backbone / task pairs. To add one, give it a config above and add it here.
SUPPORTED = {
    "vit": VTAB_TASKS + FGVC_TASKS + ["cbis_ddsm"],
    "dino": ["cbis_ddsm"],
    "swin": ["cbis_ddsm"],
    "gemma": ["cub200"],
}


def setup_environment(config=CONFIG):
    """Seed everything and create the output folder."""
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(config["save_dir"], exist_ok=True)
