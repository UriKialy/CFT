# CFT: Circuit Fine-Tuning

Official implementation of **[Adaptation Circuits for Compute-Efficient Fine-Tuning](https://arxiv.org/abs/2608.08336)**  
*Uri Z. Kialy, Gil Ben-Artzi — School of Computer Science, Ariel University*

> **Want a model or dataset added to this repo?** Let me know by [opening an issue](../../issues/new), and I'll update the repo :)


## Overview

Most Parameter-Efficient Fine-Tuning (PEFT) methods reduce trainable parameter counts, yet still pay near-full training compute per step and require long schedules to converge. **Circuit Fine-Tuning (CFT)** reduces total training compute by cutting the number of training steps needed: before any task head is trained, CFT uses node-level attribution (**EAP-IG** against an untrained near-zero linear probe) to identify a parameter-budgeted **adaptation circuit** of attention heads and MLP blocks, then fine-tunes only those pretrained weights in place with AdamW and a cosine schedule. CFT adds zero extra parameters, requires no learning-rate warmup, leaves the inference graph completely unchanged, and reaches peak accuracy in roughly **1.1×–3.6× fewer FLOPs** and **1.6×–3.8× less wall-clock time** than existing PEFT baselines.
This branch holds the CFT code: training plus the data setup for these settings.

| setting | backbone (`--backbone`) | script | epochs | hyperparameters | output |
|---|---|---|---|---|---|
| VTAB-1k, 19 tasks | `vit` | `scripts/run_vtab.sh` | 35 | `config.CFT_TASK_CONFIGS` (19-task mean 73.11 at epoch 35) | `results/cft_ep35/` |
| FGVC: CUB-200, NABirds, Oxford Flowers, Stanford Dogs, Stanford Cars | `vit` | `scripts/run_fgvc.sh` | 35 | `config.CFT_TASK_CONFIGS` | `results/fgvc/` |
| CBIS-DDSM (binary) | `vit`, `dino`, `swin` | `BACKBONE=<bb> scripts/run_cbis.sh` | 5 | `config.CBIS_CONFIGS[<bb>]` | `results/cbis_ddsm_<bb>/` |
| CUB-200 | `gemma` | `scripts/run_gemma_cub.sh` | 10 | `config.GEMMA_CUB_CONFIG` | `results/gemma_cub200/` |

Backbones:

| `--backbone` | model | input | normalization |
|---|---|---|---|
| `vit` (default) | `google/vit-base-patch16-224-in21k` (ViT-B/16, ImageNet-21k) | 224 | [-1, 1] |
| `dino` | `facebook/dinov2-with-registers-base-imagenet1k-1-layer` (DINOv2-B/14 + registers) | 224 | ImageNet |
| `swin` | `microsoft/swinv2-base-patch4-window8-256` (Swinv2-B) | 256 | ImageNet |
| `gemma` | `google/gemma-3-4b-it` (generative VLM, see [Gemma-3 on CUB-200](#gemma-3-on-cub-200)) | processor | processor |

Every run tests after every epoch (`--test-epochs 10 20 30 35` to test less often; the last epoch is
always tested). The reported number is the last epoch, not the best one. Each task writes one JSON
with the test accuracy and F1 at every tested epoch (binary F1 of the malignant class on CBIS-DDSM,
macro-F1 elsewhere), the backbone, the selected nodes and the fine-tuned share of the backbone.
`python scripts/summarize.py <results folder>` prints the table (`--epochs` picks the columns).

Other backbone/task pairs are rejected (`config.SUPPORTED`). To add one, add its hyperparameters to
`config.py` and the pair to `SUPPORTED`; a new vision backbone also needs an entry in `backbones.py`.

## Setup

Tested on one RTX 4090 / RTX A6000 (48 GB), Python 3.12, CUDA 12.4.

```bash
bash scripts/setup_env.sh          # pip install -r requirements.txt, then prints the torch / transformers versions
bash scripts/download_vtab.sh      # VTAB-1k -> data/vtab-1k, then checks every task has 1000 train images
```

Backbones are downloaded from the HuggingFace hub on first use. torch 2.6 and transformers 4.52.4 are
pinned: Gemma-3 and DINOv2-with-registers need transformers ≥4.52, transformers 5 renamed the ViT
modules, and the Swinv2 checkpoint (`pytorch_model.bin` only) needs torch ≥2.6.

## VTAB-1k (ViT)

```bash
bash scripts/run_vtab.sh                       # all 19 tasks
TASKS="dtd eurosat" bash scripts/run_vtab.sh   # a subset
```

- Train on all 1000 images of `train800val200.txt`, test on `test.txt`. No augmentation: resize to
  224 (bicubic), normalize to [-1, 1]. The 200 validation images are not held out.
- Per-task hyperparameters (lr, weight decay, label smoothing, batch size, dropout, budget in % of
  backbone parameters) are in `config.CFT_TASK_CONFIGS`. Override any of them on the command line,
  e.g. `python run_cft.py --tasks dtd --lr 5e-4 --budget 15`.
- Pipeline per task (`run_cft.py`): EAP-IG discovery on 15% of the train set with a fresh head
  (patch-shuffle corruption, log-prob-difference metric, 6 IG steps) → greedy node selection up to
  the budget (`circuit_discovery.select_nodes_by_param_budget`) → fine-tune the selected heads/MLPs,
  all LayerNorms and the head with AdamW and cosine decay (no lr warmup).

## FGVC (ViT)

```bash
python scripts/prep_fgvc.py --out data/fgvc --cub-tgz /path/to/CUB_200_2011.tgz --nabirds-tgz /path/to/nabirds.tar.gz
bash scripts/run_fgvc.sh
```

CUB-200-2011 (https://www.vision.caltech.edu/datasets/cub_200_2011/) and NABirds
(https://dl.allaboutbirds.org/nabirds) need a manual download; Flowers, Dogs and Cars download
automatically. Protocol from the VPT paper: Resize 256 → RandomCrop 224 + horizontal flip for
training, CenterCrop for test, ImageNet normalization, official train/test splits. CFT trains a
5-epoch linear probe of the head before discovery (`--pretrain-head`), runs discovery on the whole
train set with 12 IG steps.

## CBIS-DDSM (ViT, DINOv2, Swinv2)

```bash
kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p data/raw --unzip
python scripts/prep_cbis.py --src data/raw --out data/cbis_ddsm   # cropped lesions, 224x224, MALIGNANT=1
BACKBONE=vit  bash scripts/run_cbis.sh
BACKBONE=dino bash scripts/run_cbis.sh
BACKBONE=swin bash scripts/run_cbis.sh
```

2863 train / 704 test images (428 benign, 276 malignant), official split. 5 epochs,
cutout corruption for discovery (one random 64×64 square zeroed per image), discovery on 4% of train.
Per-backbone hyperparameters are in `config.CBIS_CONFIGS`: DINOv2 and Swinv2 come from a 5-epoch study
(binary F1 67.6 and 66.9), ViT from a 10-epoch study. CBIS-DDSM has no validation split, so these
were selected on test. Report binary F1 (malignant) next to accuracy; the set is imbalanced.

DINOv2 and Swinv2 run the same code as ViT through `backbones.py`. Nodes are the heads and MLPs of
every block (Swin stages are flattened into one block index). Always trained: every block norm and
the final norm; DINOv2 also trains its LayerScale; Swin also trains the embedding and patch-merging
norms. The patch grid of the patch-shuffle corruption is 16 px (14 px for DINOv2).

## Gemma-3 on CUB-200

```bash
python scripts/prep_fgvc.py --out data/fgvc --cub-tgz /path/to/CUB_200_2011.tgz --tasks cub200
huggingface-cli login                  # Gemma-3 is gated: accept its license on the hub first
bash scripts/run_gemma_cub.sh
```

`gemma_cft.py` fine-tunes Gemma-3-4B-IT as a generative classifier, ported from the
CFT_Gemma3_4B_IT_CUB200 notebook (75.1% after 10 epochs). Hyperparameters (`config.GEMMA_CUB_CONFIG`):
lr 5e-5, weight decay 0.01, effective batch 32, budget 17% of all Gemma parameters (vision tower
included), discovery on 20% of train with 8 IG steps, 10 epochs.

- Prompt: `Classify this image into one of: [<names>]. Answer with the class name only.` The 200
  species names come from `data/fgvc/cub200/classes.txt`, written by `prep_fgvc.py`.
- Discovery: nodes are the language-model heads (scored at the `o_proj` input) and MLPs. Each clean
  image is paired with an image of the class it is most often confused with (zero-shot answers on the
  discovery images; the test set is not used). Activations are interpolated clean↔counterfactual,
  and the objective is the cross-entropy of the first answer token.
- Training: selected heads (masked q/k/v/o rows, GQA-aware), selected MLPs and all RMSNorms in bf16.
  Loss: cross-entropy on the answer tokens and `<end_of_turn>`, so generation stops after the answer.
  No label smoothing, dropout, augmentation or `--pretrain-head`. The batch is reached by gradient
  accumulation of `GEMMA_MICRO_BATCH` images (default 4).
- Test: greedy generation (`GEMMA_EVAL_BATCH`, default 16), answer matched to a class name;
  unmatched answers count as wrong. Accuracy and macro-F1.

## Flags

`python run_cft.py --help` lists them. The main ones:

- Hyperparameters: `--budget`, `--lr`, `--wd`, `--label-smoothing`, `--dropout`, `--batch-size`, `--epochs`, `--seed`.
- Discovery: `--discovery-pct`, `--ig-steps`, `--corruption` (patch_shuffle or cutout), `--pretrain-head`.
- Data and output: `--tasks`, `--data-dir`, `--train-file`, `--fgvc`, `--test-epochs`, `--out`, `--model-name`.

## Files

| file | role |
|---|---|
| `config.py` | global settings, per-task hyperparameters, supported backbone/task pairs |
| `backbones.py` | ViT / DINOv2 / Swinv2 checkpoints, input size, normalization, per-block view |
| `gemma_cft.py` | Gemma-3 discovery, masking, generative training and test |
| `dataset.py` | list-file datasets, GPU caching (big test sets in GPU-sized chunks) |
| `circuit_discovery.py` | EAP-IG node attribution (ViT, DINOv2, Swinv2), head pre-training, budgeted node selection |
| `methods.py` | CFT model: unfreeze selected nodes with per-head gradient masks |
| `training.py` | training loop, accuracy and F1 |
| `run_cft.py` | CLI for one or more tasks |
| `scripts/` | environment, data download/prep, run scripts, results table |
