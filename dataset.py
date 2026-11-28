"""Dataset loading. Every task is a folder with list files of "<relative image path> <label>" lines.

VTAB-1k and CBIS-DDSM: no augmentation, resize to the backbone's input size (224; Swin 256), normalize
with the backbone's mean/std (ViT-21k: [-1, 1]; DINOv2, Swin: ImageNet); both splits cached on GPU.
FGVC: VPT protocol (Resize 256, RandomCrop 224 + horizontal flip for train, CenterCrop for test,
ImageNet normalization); train is not cached because the augmentation differs every epoch.
"""
import bisect
import math
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ListDataset(Dataset):
    def __init__(self, root, split_file, transform):
        self.transform = transform
        self.samples = []
        with open(os.path.join(root, split_file)) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    self.samples.append((os.path.join(root, parts[0]), int(parts[1])))
        self.num_classes = max(s[1] for s in self.samples) + 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


class GPUCachedDataset(Dataset):
    """Whole split as tensors on the GPU, in chunks of 64 to avoid one huge allocation."""

    def __init__(self, base, device):
        self.num_classes = base.num_classes
        self._imgs, self._labs, self._cs = [], [], []
        for imgs, labs in DataLoader(base, batch_size=64, num_workers=4, shuffle=False):
            self._imgs.append(imgs.to(device))
            self._labs.append(labs.to(device))
            self._cs.append((self._cs[-1] if self._cs else 0) + len(labs))
        print(f"  cached {len(self)} images on {device}")

    def __len__(self):
        return self._cs[-1] if self._cs else 0

    def __getitem__(self, idx):
        c = bisect.bisect_right(self._cs, idx)
        o = idx - (self._cs[c - 1] if c > 0 else 0)
        return self._imgs[c][o], self._labs[c][o]


class ChunkSwapCache(Dataset):
    """Large test sets: tensors stay in CPU RAM; one chunk at a time is moved to the GPU.
    Reads must be in order (shuffle=False), as in evaluation."""

    def __init__(self, base, device, n_chunks):
        torch.multiprocessing.set_sharing_strategy("file_system")  # many workers: avoid "Too many open files"
        self.num_classes = base.num_classes
        imgs, labs = zip(*DataLoader(base, batch_size=64, num_workers=4, shuffle=False))
        imgs, labs = torch.cat(imgs), torch.cat(labs)
        size = math.ceil(len(labs) / n_chunks)
        self._chunks = [(imgs[i:i + size].clone(), labs[i:i + size].clone()) for i in range(0, len(labs), size)]
        self._cs = list(torch.tensor([len(c[1]) for c in self._chunks]).cumsum(0).tolist())
        self._device, self._active, self._gpu = device, -1, None
        print(f"  cached {len(self)} images in CPU RAM, {len(self._chunks)} GPU chunks")

    def __len__(self):
        return self._cs[-1]

    def __getitem__(self, idx):
        c = bisect.bisect_right(self._cs, idx)
        if c != self._active:
            self._gpu = None
            torch.cuda.empty_cache()
            self._gpu = tuple(t.to(self._device) for t in self._chunks[c])
            self._active = c
        o = idx - (self._cs[c - 1] if c > 0 else 0)
        return self._gpu[0][o], self._gpu[1][o]


def vtab_transform(size, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def fgvc_transform(size, train):
    resize = int(size * 256 / 224)
    crop = [transforms.RandomCrop(size), transforms.RandomHorizontalFlip()] if train else [transforms.CenterCrop(size)]
    return transforms.Compose([
        transforms.Resize(resize), *crop, transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _cache(ds, device, max_gpu_gb, size=224):
    """GPU-cache a split, or chunk it through the GPU when it is larger than max_gpu_gb."""
    gb = len(ds) * 3 * size * size * 4 / 2**30
    if gb <= max_gpu_gb:
        return GPUCachedDataset(ds, device)
    return ChunkSwapCache(ds, device, n_chunks=math.ceil(gb / max_gpu_gb))


def load_task(task, config, device=None, fgvc=False):
    """Returns (train_ds, test_ds, num_classes) for a task folder under config["data_dir"]."""
    root = os.path.join(config["data_dir"], task)
    size = config["image_size"]
    if fgvc:
        train = ListDataset(root, "train.txt", fgvc_transform(size, train=True))
        test = ListDataset(root, "test.txt", fgvc_transform(size, train=False))
    else:
        tf = vtab_transform(size, config.get("norm_mean", [0.5] * 3), config.get("norm_std", [0.5] * 3))
        train = ListDataset(root, config["train_file"], tf)
        test = ListDataset(root, config["test_file"], tf)
    num_classes = max(train.num_classes, test.num_classes)
    print(f"  {task}: train {len(train)} | test {len(test)} | classes {num_classes}")
    if config["use_gpu_cache"] and device is not None and torch.cuda.is_available():
        max_gb = float(os.environ.get("CFT_TEST_GPU_GB", "6"))
        if not fgvc:
            train = GPUCachedDataset(train, device)
        test = _cache(test, device, max_gb, size)
    return train, test, num_classes
