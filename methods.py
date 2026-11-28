"""CFT model: pretrained ViT / DINOv2 / Swinv2 with only the selected circuit nodes, the norms and the
head trainable. Head-level selectivity inside the shared Q/K/V/O matrices uses gradient masks."""
from collections import defaultdict

import torch
import torch.nn as nn

from backbones import blocks, final_norms, load_model, new_head


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model):
    return sum(p.numel() for p in model.parameters())


def apply_cft(model, num_classes, config, selected_nodes=None, nodes_map=None):
    """Apply CFT: freeze everything, then unfreeze only circuit nodes + head.
    Uses gradient masking for head-level selectivity within shared Q/K/V/O matrices.
    """
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Unfreeze the small, cheap-to-tune pieces regardless of circuit selection:
    # every per-block norm (+ DINOv2 LayerScale), and the final pre-classifier LayerNorm.
    blks = blocks(model)
    for mod in [m for b in blks for m in b["always_on"]] + final_norms(model):
        for param in mod.parameters():
            param.requires_grad = True

    if selected_nodes is None:
        return model
    if nodes_map is None:
        raise ValueError("apply_cft: nodes_map must be provided when selected_nodes is not None")

    num_layers = len(blks)

    selected_heads_per_layer = defaultdict(set)
    selected_mlps = set()
    selected_nodes = list(selected_nodes)
    for node_name in selected_nodes:
        if node_name not in nodes_map:
            raise ValueError(f"apply_cft: unknown node '{node_name}' (not found in nodes_map)")
        info = nodes_map[node_name]
        node_type = info.get("type")
        layer_idx = info.get("layer_idx")
        if not isinstance(layer_idx, int) or layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(
                f"apply_cft: invalid layer_idx for node '{node_name}': {layer_idx}"
            )
        if node_type == "head":
            head_idx = info.get("head_idx")
            if not isinstance(head_idx, int) or head_idx < 0 or head_idx >= blks[layer_idx]["n_heads"]:
                raise ValueError(
                    f"apply_cft: invalid head_idx for node '{node_name}': {head_idx}"
                )
            selected_heads_per_layer[layer_idx].add(head_idx)
        elif node_type == "mlp":
            selected_mlps.add(layer_idx)
        else:
            raise ValueError(
                f"apply_cft: unsupported node type '{node_type}' for node '{node_name}'"
            )

    model._cft_grad_hooks = []
    model._cft_no_weight_decay_params = []

    for layer_idx, head_set in selected_heads_per_layer.items():
        blk = blks[layer_idx]
        layer = blk["module"]
        d_head = blk["dim"] // blk["n_heads"]

        mask = torch.zeros(blk["dim"])
        for h in head_set:
            mask[h * d_head : (h + 1) * d_head] = 1.0
        layer.register_buffer("_cft_head_mask", mask)

        for proj in blk["qkv"]:
            proj.weight.requires_grad = True
            model._cft_no_weight_decay_params.append(proj.weight)
            if proj.bias is not None:
                proj.bias.requires_grad = True
                model._cft_no_weight_decay_params.append(proj.bias)
            model._cft_grad_hooks.append(
                proj.weight.register_hook(
                    lambda g, layer_ref=layer: g * layer_ref._cft_head_mask.unsqueeze(1)
                )
            )
            if proj.bias is not None:
                model._cft_grad_hooks.append(
                    proj.bias.register_hook(
                        lambda g, layer_ref=layer: g * layer_ref._cft_head_mask
                    )
                )

        o_proj = blk["o"]
        o_proj.weight.requires_grad = True
        model._cft_no_weight_decay_params.append(o_proj.weight)
        model._cft_grad_hooks.append(
            o_proj.weight.register_hook(
                lambda g, layer_ref=layer: g * layer_ref._cft_head_mask.unsqueeze(0)
            )
        )
        if o_proj.bias is not None:
            o_proj.bias.requires_grad = True
            model._cft_no_weight_decay_params.append(o_proj.bias)
            model._cft_grad_hooks.append(
                o_proj.bias.register_hook(
                    lambda g, layer_ref=layer: g * layer_ref._cft_head_mask
                )
            )

    for layer_idx in selected_mlps:
        for param in blks[layer_idx]["mlp_params"]:
            param.requires_grad = True

    effective_params = 0
    for node_name in selected_nodes:
        effective_params += nodes_map[node_name]["param_count"]
    effective_params += sum(p.numel() for p in model.classifier.parameters())
    model._cft_effective_params = effective_params

    return model


def build_cft_model(num_classes, config, selected_nodes, nodes_map, device=None, dropout=None):
    """Load the pretrained backbone (config["backbone"]), attach a fresh head and apply CFT."""
    model = load_model(config.get("backbone", "vit"), config["model_name"], dropout)
    model.classifier = new_head(model, num_classes)
    nn.init.normal_(model.classifier.weight, std=1e-5)
    nn.init.zeros_(model.classifier.bias)
    model = apply_cft(model, num_classes, config, selected_nodes, nodes_map)
    if device is not None:
        model = model.to(device)
    total = count_total_params(model)
    print(f"  [cft] trainable {count_trainable_params(model):,} (effective after masking "
          f"{model._cft_effective_params:,}, {100 * model._cft_effective_params / total:.2f}%)")
    return model
