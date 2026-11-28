"""Vision backbones for CFT: ViT-B/16 (ImageNet-21k), DINOv2-B/14 (with registers), Swinv2-B.

Discovery (circuit_discovery.py) and masking (methods.py) only see the per-block view returned by
blocks(): every transformer block exposes its q/k/v/o projections, the module whose output is the
MLP output, the MLP parameters and the always-trained parameters (norms). Nodes are named
layer_<flat block index>_head_<h> / layer_<i>_mlp for every backbone (Swin stages are flattened).
Gemma-3 is a generative VLM and has its own pipeline (gemma_cft.py).
"""
import torch.nn as nn
from transformers import (AutoModelForImageClassification, Swinv2ForImageClassification,
                          ViTForImageClassification)

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# patch_size: grid of the patch-shuffle corruption used in discovery.
BACKBONES = {
    "vit":  {"model_name": "google/vit-base-patch16-224-in21k", "image_size": 224, "patch_size": 16,
             "mean": [0.5] * 3, "std": [0.5] * 3},
    "dino": {"model_name": "facebook/dinov2-with-registers-base-imagenet1k-1-layer", "image_size": 224,
             "patch_size": 14, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "swin": {"model_name": "microsoft/swinv2-base-patch4-window8-256", "image_size": 256, "patch_size": 16,
             "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "gemma": {"model_name": "google/gemma-3-4b-it", "image_size": 224, "patch_size": 16,
              "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
}


def load_model(backbone, model_name, dropout=None):
    """Pretrained classification model (its original head is replaced by the caller)."""
    kw = {} if dropout is None else {"hidden_dropout_prob": dropout, "attention_probs_dropout_prob": dropout}
    if backbone == "vit":
        return ViTForImageClassification.from_pretrained(model_name, **kw)
    if backbone == "swin":
        return Swinv2ForImageClassification.from_pretrained(model_name, **kw)
    if backbone == "dino":
        return AutoModelForImageClassification.from_pretrained(model_name, **kw)
    raise ValueError(f"unknown vision backbone {backbone!r}")


def root(model):
    """Encoder root module (holds .embeddings)."""
    for name in ("vit", "dinov2_with_registers", "dinov2", "swinv2"):
        if hasattr(model, name):
            return getattr(model, name)
    raise AttributeError(f"no supported encoder on {type(model).__name__}")


def blocks(model):
    """One dict per transformer block, in forward order."""
    r = root(model)
    out = []
    if hasattr(r.encoder, "layer"):  # ViT / DINOv2
        n_heads = model.config.num_attention_heads
        dim = model.config.hidden_size
        for layer in r.encoder.layer:
            sa = layer.attention.attention
            if hasattr(layer, "norm1"):  # DINOv2: norm1/norm2, mlp.fc1/fc2, LayerScale
                mlp_out, mlp_params = layer.mlp.fc2, list(layer.mlp.parameters())
                always = [layer.norm1, layer.norm2, layer.layer_scale1, layer.layer_scale2]
            else:  # ViT
                mlp_out = layer.output.dense
                mlp_params = list(layer.intermediate.parameters()) + list(layer.output.dense.parameters())
                always = [layer.layernorm_before, layer.layernorm_after]
            out.append({"module": layer, "qkv": [sa.query, sa.key, sa.value], "o": layer.attention.output.dense,
                        "mlp_out": mlp_out, "mlp_params": mlp_params, "always_on": always,
                        "n_heads": n_heads, "dim": dim})
    else:  # Swinv2: stages of blocks; the patch-merging norm counts as an always-on norm of the stage's last block
        for s, stage in enumerate(r.encoder.layers):
            dim = model.config.embed_dim * 2 ** s
            n_heads = model.config.num_heads[s]
            for b, block in enumerate(stage.blocks):
                sa = block.attention.self
                always = [block.layernorm_before, block.layernorm_after]
                if b == len(stage.blocks) - 1 and getattr(stage, "downsample", None) is not None:
                    always.append(stage.downsample.norm)
                out.append({"module": block, "qkv": [sa.query, sa.key, sa.value], "o": block.attention.output.dense,
                            "mlp_out": block.output.dense,
                            "mlp_params": list(block.intermediate.parameters()) + list(block.output.dense.parameters()),
                            "always_on": always, "n_heads": n_heads, "dim": dim})
    return out


def final_norms(model):
    """Norms outside the blocks that CFT always trains (final LayerNorm; Swin's embedding norm)."""
    r = root(model)
    mods = [r.layernorm]
    if hasattr(r.embeddings, "norm"):
        mods.append(r.embeddings.norm)
    return mods


def new_head(model, num_classes):
    """Fresh linear head on the backbone's pooled features."""
    return nn.Linear(model.classifier.in_features, num_classes)
