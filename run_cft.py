#!/usr/bin/env python3
"""Circuit Fine-Tuning (CFT) on one or more tasks.

Steps per task: load data -> discover the circuit with EAP-IG on a fresh-head backbone -> select
nodes up to the parameter budget -> fine-tune only those nodes, the norms and the head -> report test
accuracy and F1 at every epoch (or --test-epochs).

Supported pairs (config.SUPPORTED): vit (ViT-B/16 in21k) on VTAB-1k, FGVC and CBIS-DDSM;
dino (DINOv2-B/14 with registers) and swin (Swinv2-B 256) on CBIS-DDSM; gemma (Gemma-3-4B-IT,
generative, see gemma_cft.py) on CUB-200. Hyperparameters: config.CFT_TASK_CONFIGS (ViT),
config.CBIS_CONFIGS (CBIS-DDSM, per backbone), config.GEMMA_CUB_CONFIG; the flags below override them.
The scripts in scripts/ hold the full commands (epochs, corruption, discovery size) per setting.

Examples:
    python run_cft.py --tasks dtd eurosat                       # VTAB-1k, paper hyperparameters
Results: <out>/<task>.json (one file per task, overwritten).
"""
import argparse
import gc
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch

from backbones import BACKBONES, load_model, new_head
from circuit_discovery import discover_circuits_eap_ig, select_nodes_by_param_budget
from config import CBIS_CONFIGS, CFT_TASK_CONFIGS, CONFIG, GEMMA_CUB_CONFIG, SUPPORTED, VTAB_TASKS, setup_environment
from dataset import load_task
from methods import build_cft_model
from training import test_epoch_set, train_and_evaluate


def find_circuit(task_cfg, train_ds, num_classes, config, args, device):
    """Returns (selected node names, nodes_map, used params, backbone params, head state or None)."""
    model = load_model(config["backbone"], config["model_name"])
    model.classifier = new_head(model, num_classes)
    torch.nn.init.zeros_(model.classifier.bias)
    model = model.to(device)
    head_state = None
    model.eval()
    info = discover_circuits_eap_ig(model, train_ds, config, device, corruption=args.corruption)
    nodes_map, sorted_nodes = info["nodes_map"], info["sorted_nodes"]
    backbone = sum(p.numel() for n, p in model.named_parameters() if "classifier" not in n)
    budget = args.budget if args.budget is not None else task_cfg["cft_budget"]
    selected, used = select_nodes_by_param_budget(sorted_nodes, nodes_map, backbone, budget)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return list(selected), nodes_map, used, backbone, head_state


def task_config(task, args):
    if args.backbone == "gemma":
        task_cfg = dict(GEMMA_CUB_CONFIG)
    elif task == "cbis_ddsm":
        task_cfg = dict(CBIS_CONFIGS[args.backbone])
    else:
        task_cfg = dict(CFT_TASK_CONFIGS[task])
    for key, val in [("lr", args.lr), ("wd", args.wd), ("label_smoothing", args.label_smoothing),
                     ("dropout", args.dropout), ("batch_size", args.batch_size)]:
        if val is not None:
            task_cfg[key] = val
    return task_cfg


def run_task(task, config, args, device):
    task_cfg = task_config(task, args)
    print(f"\n### {task} [{config['backbone']}]: {task_cfg}")
    if config["backbone"] == "gemma":
        from gemma_cft import run_task_gemma
        return run_task_gemma(task, task_cfg, config, args, device)
    train_ds, test_ds, num_classes = load_task(task, config, device, fgvc=args.fgvc)
    selected, nodes_map, used, backbone, head_state = find_circuit(task_cfg, train_ds, num_classes, config, args, device)

    torch.manual_seed(config["seed"])
    model = build_cft_model(num_classes, config, selected, nodes_map, device, dropout=task_cfg["dropout"])
    if head_state is not None:
        model.classifier.load_state_dict(head_state)
    test_epochs = test_epoch_set(args)
    res = train_and_evaluate(model, train_ds, test_ds, num_classes, task_cfg, args.epochs, test_epochs, device)
    res.update(task=task, backbone=config["backbone"], model_name=config["model_name"],
               config=task_cfg, epochs=args.epochs,
               selected_nodes=selected, used_params=used, backbone_params=backbone,
               budget_pct_actual=100 * used / backbone, train_images=len(train_ds), test_images=len(test_ds))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{task}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"  {task}: final acc {res['final_acc']:.2f}  F1 {res['final_f1']:.2f}  "
          f"(budget {res['budget_pct_actual']:.1f}%, {len(selected)} nodes)")
    del model, train_ds, test_ds
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=VTAB_TASKS)
    p.add_argument("--backbone", default="vit", choices=list(BACKBONES))
    p.add_argument("--model-name", default=None, help="HF checkpoint (default: the backbone's, see backbones.py)")
    p.add_argument("--data-dir", default=None, help="folder holding one sub-folder per task")
    p.add_argument("--train-file", default=None, help="train list file (default config: train800val200.txt)")
    p.add_argument("--fgvc", action="store_true", help="FGVC protocol: train.txt/test.txt, augmentation")
    p.add_argument("--epochs", type=int, default=CONFIG["num_epochs"])
    p.add_argument("--test-epochs", type=int, nargs="+", default=None,
                   help="epochs to test at (default: every epoch; the last epoch is always tested)")
    p.add_argument("--out", default=None, help="results folder (default results/<run name>)")
    p.add_argument("--seed", type=int, default=CONFIG["seed"])
    # Hyperparameter overrides (default: the task's config, see above)
    p.add_argument("--budget", type=float, default=None, help="%% of backbone params fine-tuned")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    # Discovery
    p.add_argument("--pretrain-head", action="store_true", help="5-epoch linear probe before discovery")
    p.add_argument("--discovery-pct", type=float, default=CONFIG["cft_discovery_pct"])
    p.add_argument("--ig-steps", type=int, default=CONFIG["cft_ig_steps"])
    p.add_argument("--corruption", default="patch_shuffle", choices=["patch_shuffle", "cutout"],
                   help="discovery corruption: patch_shuffle (VTAB, FGVC) or cutout (CBIS-DDSM)")
    args = p.parse_args()

    bb = BACKBONES[args.backbone]
    config = dict(CONFIG, seed=args.seed, cft_discovery_pct=args.discovery_pct, cft_ig_steps=args.ig_steps,
                  backbone=args.backbone,
                  model_name=args.model_name or bb["model_name"], image_size=bb["image_size"],
                  patch_size=bb["patch_size"], norm_mean=bb["mean"], norm_std=bb["std"])
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.train_file:
        config["train_file"] = args.train_file
    unsupported = [t for t in args.tasks if t not in SUPPORTED[args.backbone]]
    if unsupported:
        p.error(f"--backbone {args.backbone} supports {SUPPORTED[args.backbone]}, not {unsupported}")
    if args.out is None:
        tag = "" if args.backbone == "vit" else f"{args.backbone}_"
        args.out = os.path.join(config["save_dir"], f"{tag}cft_ep{args.epochs}")
    setup_environment(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task in args.tasks:
        run_task(task, config, args, device)


if __name__ == "__main__":
    main()
