"""CFT training loop: AdamW (no weight decay on the gradient-masked attention weights), cosine decay
per step, label smoothing. Test accuracy and F1 (binary F1 of class 1 on 2-class
tasks such as CBIS-DDSM, else macro-F1) at the chosen epochs."""
import math
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ChunkSwapCache, GPUCachedDataset


def test_epoch_set(args):
    """Epochs to test at: every epoch by default (args.test_epochs None); always includes the last one."""
    if args.test_epochs is None:
        return set(range(1, args.epochs + 1))
    return set(e for e in args.test_epochs if e <= args.epochs) | {args.epochs}


def macro_f1(conf):
    """conf[i, j] = count of true class i predicted as j. Mean F1 over classes present in test."""
    tp = conf.diag().float()
    prec = tp / conf.sum(0).clamp(min=1)
    rec = tp / conf.sum(1).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    return f1[conf.sum(1) > 0].mean().item()


def f1_score(conf):
    """Binary tasks (CBIS-DDSM): F1 of class 1 (malignant). Otherwise macro-F1."""
    if conf.shape[0] != 2:
        return macro_f1(conf)
    tp = conf[1, 1].item()
    return 2 * tp / max(2 * tp + conf[0, 1].item() + conf[1, 0].item(), 1)


@torch.no_grad()
def evaluate(model, loader, num_classes, device, on_gpu):
    model.eval()
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    for images, labels in loader:
        if not on_gpu:
            images, labels = images.to(device), labels.to(device)
        preds = model(pixel_values=images).logits.argmax(1)
        conf += torch.bincount(labels * num_classes + preds, minlength=num_classes ** 2).view(num_classes, num_classes)
    model.train()
    return 100.0 * conf.diag().sum().item() / conf.sum().item(), 100.0 * f1_score(conf)


def train_and_evaluate(model, train_ds, test_ds, num_classes, task_cfg, epochs, test_epochs, device):
    """task_cfg: lr, wd, label_smoothing, batch_size.
    Returns test_history {epoch: {"acc", "f1"}}, final_acc, final_f1, train_time, peak_mem_mb."""
    cached = lambda ds: isinstance(ds, (GPUCachedDataset, ChunkSwapCache))  # noqa: E731
    bs = task_cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=0 if cached(train_ds) else 8, pin_memory=not cached(train_ds),
                              persistent_workers=not cached(train_ds))
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0 if cached(test_ds) else 8)

    params = [p for p in model.parameters() if p.requires_grad]
    no_decay = {id(p) for p in getattr(model, "_cft_no_weight_decay_params", [])}
    groups = [{"params": [p for p in params if id(p) not in no_decay], "weight_decay": task_cfg["wd"]},
              {"params": [p for p in params if id(p) in no_decay], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], lr=task_cfg["lr"])

    total = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    criterion = nn.CrossEntropyLoss(label_smoothing=task_cfg["label_smoothing"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t0, history = time.time(), {}
    for epoch in range(1, epochs + 1):
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            if not cached(train_ds):
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(pixel_values=images).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
        line = f"    Ep {epoch:2d}/{epochs} -- Loss: {loss_sum / seen:.4f}, Train: {100 * correct / seen:.1f}%"
        if epoch in test_epochs:
            acc, f1 = evaluate(model, test_loader, num_classes, device, cached(test_ds))
            history[epoch] = {"acc": acc, "f1": f1}
            line += f" | Test: {acc:.2f}% F1: {f1:.2f}"
        print(line, flush=True)
    last = history[max(history)]
    return {"test_history": history, "final_acc": last["acc"], "final_f1": last["f1"],
            "train_time_s": time.time() - t0,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0}
