"""CFT on Gemma-3-4B-IT, a generative VLM, on CUB-200 (run_cft.py --backbone gemma, scripts/run_gemma_cub.sh).

Ported from CFT_Gemma3_4B_IT_CUB200.ipynb:
  - The model answers "Classify this image into one of: [names]. Answer with the class name only."
    Class names come from <task folder>/classes.txt (one per line, in label order; written by
    scripts/prep_fgvc.py).
  - Discovery (EAP-IG, as in the notebook): clean = (image of class y), counterfactual = (image of the
    class y is most often confused with, from zero-shot predictions on the discovery samples; the test
    set is not used). Activations of every head (o_proj input, so each head has its own channels) and
    MLP of the language model are interpolated clean<->counterfactual; the objective is the
    cross-entropy of the first answer token.
  - Scores are normalized and nodes selected exactly as for the vision backbones
    (circuit_discovery.select_nodes_by_param_budget; budget = % of all Gemma parameters).
  - Training: selected heads (gradient-masked q/k/v/o rows, GQA-aware), selected MLPs and all RMSNorms;
    AdamW with config.GEMMA_CUB_CONFIG (no decay on the masked projections), cosine decay per step,
    cross-entropy on the answer tokens and <end_of_turn> (so generation stops after the answer),
    batch size via gradient accumulation of micro-batches.
  - Test: greedy generation, answer matched to a class name; accuracy and macro-F1 at every test epoch.
Dropout and label smoothing are not used.
"""
import gc
import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from circuit_discovery import select_nodes_by_param_budget
from dataset import ListDataset
from training import macro_f1, test_epoch_set

MICRO_BATCH = int(os.environ.get("GEMMA_MICRO_BATCH", "4"))
EVAL_BATCH = int(os.environ.get("GEMMA_EVAL_BATCH", "16"))
MAX_NEW_TOKENS = 16


# ----------------------------------------------------------------------------- data / prompts
def class_names(root, task, num_classes):
    path = os.path.join(root, "classes.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: Gemma needs class names (scripts/prep_fgvc.py writes it)")
    with open(path) as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) < num_classes:
        raise ValueError(f"{task}: {len(names)} class names for {num_classes} classes")
    return names[:num_classes]


def prompt(names):
    return f"Classify this image into one of: [{', '.join(names)}]. Answer with the class name only."


def user_msg(image, question):
    return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}


def match_answer(answer, names):
    """Fuzzy match of the generated text to a class index, -1 if nothing matches (notebook rules)."""
    a = answer.strip().lower()
    for i, n in enumerate(names):
        if n.lower() == a:
            return i
    for i, n in sorted(enumerate(names), key=lambda x: -len(x[1])):
        if n.lower() in a:
            return i
    for i, n in enumerate(names):
        if a and a in n.lower():
            return i
    words, best_i, best = set(a.split()), -1, 0
    for i, n in enumerate(names):
        k = len(words & set(n.lower().split()))
        if k > best:
            best_i, best = i, k
    if best_i >= 0:
        return best_i
    for num in re.findall(r"\d+", a):
        for i, n in enumerate(names):
            if n.strip() == num:
                return i
    return -1


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, processor, ds, indices, question, names):
    """Greedy answers for ds[indices] -> list of predicted class indices (-1 = no match)."""
    model.eval()
    preds = []
    for s in range(0, len(indices), EVAL_BATCH):
        batch = [[user_msg(ds[i][0], question)] for i in indices[s:s + EVAL_BATCH]]
        inputs = processor.apply_chat_template(batch, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        for row in out[:, inputs["input_ids"].shape[1]:]:  # left padding: new tokens start here
            text = processor.decode(row, skip_special_tokens=True)
            if len(preds) < 3:
                print(f"    sample answer: {text!r}")
            preds.append(match_answer(text, names))
    return preds


def evaluate(model, processor, ds, question, names):
    """(accuracy %, macro-F1 %) on the whole split; unmatched answers count as wrong."""
    preds = predict(model, processor, ds, list(range(len(ds))), question, names)
    c = len(names)
    labels = torch.tensor([lab for _, lab in ds.samples])
    p = torch.tensor([x if x >= 0 else c for x in preds])
    conf = torch.bincount(labels * (c + 1) + p, minlength=(c + 1) ** 2).view(c + 1, c + 1)
    return 100.0 * (p == labels).float().mean().item(), 100.0 * macro_f1(conf)


# ----------------------------------------------------------------------------- nodes / discovery
def lm(model):
    return model.model.language_model


def text_cfg(model):
    return model.config.text_config


def get_gemma_nodes(model):
    """One node per query head and per MLP of the language model; K/V rows shared under GQA are
    counted fractionally (as in the notebook)."""
    tc = text_cfg(model)
    hd, d, nh, nkv = tc.head_dim, tc.hidden_size, tc.num_attention_heads, tc.num_key_value_heads
    head_params = int((hd * d) * (1 + 2 * nkv / nh) + hd * d)
    nodes = {}
    for i, layer in enumerate(lm(model).layers):
        for h in range(nh):
            nodes[f"layer_{i}_head_{h}"] = {"type": "head", "layer_idx": i, "head_idx": h, "param_count": head_params}
        nodes[f"layer_{i}_mlp"] = {"type": "mlp", "layer_idx": i,
                                   "param_count": sum(p.numel() for p in layer.mlp.parameters())}
    print(f"  {len(nodes)} nodes ({nh * len(lm(model).layers)} heads + {len(lm(model).layers)} MLPs)")
    return nodes


def _vlm_input(processor, model, image, question):
    return processor.apply_chat_template([user_msg(image, question)], add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt").to(model.device)


def discover(model, processor, ds, idx, names, question, config):
    """EAP-IG on (clean, counterfactual) pairs. Returns sorted_nodes, nodes_map."""
    ig_steps = config["cft_ig_steps"]
    layers = lm(model).layers
    tc = text_cfg(model)
    nh, hd = tc.num_attention_heads, tc.head_dim
    nodes_map = get_gemma_nodes(model)
    scores = {n: 0.0 for n in nodes_map}

    # counterfactual class = most frequent wrong zero-shot answer for the class (else the next class)
    labels = [ds.samples[i][1] for i in idx]
    preds = predict(model, processor, ds, list(idx), question, names)
    print(f"  zero-shot acc on the {len(idx)} discovery images: {100 * np.mean(np.array(preds) == labels):.1f}%")
    confused = defaultdict(Counter)
    for y, p in zip(labels, preds):
        if p >= 0 and p != y:
            confused[y][p] += 1
    by_class = defaultdict(list)
    for i, (_, y) in enumerate(ds.samples):
        by_class[y].append(i)
    rng = np.random.default_rng(config["seed"])

    def capture_in(store, key):  # attention: per-head outputs = input of o_proj
        def hook(mod, inp):
            store[key] = inp[0].detach()
        return hook

    def capture_out(store, key):
        def hook(mod, inp, out):
            store[key] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    def run_capture(inputs):
        acts, hs = {}, []
        for i, layer in enumerate(layers):
            hs.append(layer.self_attn.o_proj.register_forward_pre_hook(capture_in(acts, f"{i}_attn")))
            hs.append(layer.mlp.register_forward_hook(capture_out(acts, f"{i}_mlp")))
        with torch.no_grad():
            model(**inputs)
        for h in hs:
            h.remove()
        return acts

    model.eval()
    for p in model.parameters():  # gradients only w.r.t. the interpolated activations
        p.requires_grad = False
    t0, n_done = time.time(), 0
    for ci in idx:
        img, y = ds[ci]
        cf_class = confused[y].most_common(1)[0][0] if confused[y] else (y + 1) % len(names)
        pool = by_class.get(cf_class) or [j for j in range(len(ds)) if ds.samples[j][1] != y]
        cf_img = ds[int(rng.choice(pool))][0]
        target = processor.tokenizer.encode(names[y], add_special_tokens=False)
        if not target:
            continue
        clean_in = _vlm_input(processor, model, img, question)
        clean = run_capture(clean_in)
        cf = run_capture(_vlm_input(processor, model, cf_img, question))
        sample = {n: 0.0 for n in nodes_map}
        for k in range(1, ig_steps + 1):
            alpha, interp = k / ig_steps, {}

            def interpolated(key, orig, alpha=alpha, interp=interp, clean=clean, cf=cf):
                c, x = clean[key], cf[key]
                m = min(c.shape[1], x.shape[1])  # the two prompts can differ in length
                res = orig.detach().clone()
                res[:, :m] = alpha * c[:, :m] + (1 - alpha) * x[:, :m]
                res.requires_grad_(True)
                interp[key] = res
                return res

            def interp_in(key):
                def hook(mod, inp):
                    return (interpolated(key, inp[0]),) + tuple(inp[1:])
                return hook

            def interp_out(key):
                def hook(mod, inp, out):
                    if isinstance(out, tuple):
                        return (interpolated(key, out[0]),) + tuple(out[1:])
                    return interpolated(key, out)
                return hook

            hs = []
            for i, layer in enumerate(layers):
                hs.append(layer.self_attn.o_proj.register_forward_pre_hook(interp_in(f"{i}_attn")))
                hs.append(layer.mlp.register_forward_hook(interp_out(f"{i}_mlp")))
            model.zero_grad(set_to_none=True)
            logits = model(**clean_in).logits[0, -1].float().unsqueeze(0)
            F.cross_entropy(logits, torch.tensor([target[0]], device=logits.device)).backward()
            for h in hs:
                h.remove()
            for key, t in interp.items():
                if t.grad is None:
                    continue
                c, x = clean[key], cf[key]
                m = min(c.shape[1], x.shape[1])
                attr = ((c[:, :m] - x[:, :m]).float() * t.grad[:, :m].float()).mean(dim=(0, 1))
                i, kind = key.split("_")
                if kind == "attn":  # o_proj input: channels h*hd:(h+1)*hd are head h
                    for h in range(nh):
                        sample[f"layer_{i}_head_{h}"] += abs(attr[h * hd:(h + 1) * hd].sum().item())
                else:
                    sample[f"layer_{i}_mlp"] += abs(attr.sum().item())
        for n in scores:
            scores[n] += sample[n] / ig_steps
        n_done += 1
        torch.cuda.empty_cache()
    model.zero_grad(set_to_none=True)
    print(f"  discovery: {n_done} pairs in {time.time() - t0:.0f}s")
    for n in scores:
        scores[n] /= max(n_done, 1)
    norm = {n: s / nodes_map[n]["param_count"] for n, s in scores.items()}
    return sorted(norm.items(), key=lambda x: -x[1]), nodes_map


# ----------------------------------------------------------------------------- CFT masking
def apply_cft_gemma(model, selected, nodes_map):
    """Freeze all; unfreeze selected heads (masked q/k/v/o), selected MLPs, all norms.
    Returns the parameters that get no weight decay (the masked projections)."""
    for p in model.parameters():
        p.requires_grad = False
    tc = text_cfg(model)
    nh, nkv, hd = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
    group = nh // nkv
    heads, mlps = defaultdict(set), set()
    for n in selected:
        info = nodes_map[n]
        if info["type"] == "head":
            heads[info["layer_idx"]].add(info["head_idx"])
        else:
            mlps.add(info["layer_idx"])
    no_decay, model._cft_grad_hooks = [], []
    for li, hs in heads.items():
        attn = lm(model).layers[li].self_attn
        q_mask = torch.zeros(nh * hd)
        kv_mask = torch.zeros(nkv * hd)
        for h in hs:
            q_mask[h * hd:(h + 1) * hd] = 1
            kv_mask[(h // group) * hd:(h // group + 1) * hd] = 1
        for proj, mask, dim in [(attn.q_proj, q_mask, 1), (attn.k_proj, kv_mask, 1), (attn.v_proj, kv_mask, 1),
                                (attn.o_proj, q_mask, 0)]:
            m = mask.to(proj.weight.device, proj.weight.dtype)
            m = m.unsqueeze(1) if dim == 1 else m.unsqueeze(0)
            proj.weight.requires_grad = True
            no_decay.append(proj.weight)
            model._cft_grad_hooks.append(proj.weight.register_hook(lambda g, m=m: g * m))
            if proj.bias is not None and dim == 1:
                mb = mask.to(proj.bias.device, proj.bias.dtype)
                proj.bias.requires_grad = True
                no_decay.append(proj.bias)
                model._cft_grad_hooks.append(proj.bias.register_hook(lambda g, m=mb: g * m))
    for li in mlps:
        for p in lm(model).layers[li].mlp.parameters():
            p.requires_grad = True
    for n, p in model.named_parameters():
        if "norm" in n.lower():
            p.requires_grad = True
    return no_decay


# ----------------------------------------------------------------------------- training
def _train_batch(processor, model, ds, idx, question, names):
    """Chat inputs with the answer; labels = answer tokens only (-100 elsewhere)."""
    msgs = [[user_msg(ds[i][0], question),
             {"role": "assistant", "content": [{"type": "text", "text": names[ds.samples[i][1]]}]}] for i in idx]
    inputs = processor.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                           padding=True).to(model.device)
    ids = inputs["input_ids"]
    labels = torch.full_like(ids, -100)
    for r, i in enumerate(idx):
        ans = processor.tokenizer.encode(names[ds.samples[i][1]], add_special_tokens=False)
        seq = ids[r].tolist()
        for j in range(len(seq) - len(ans), -1, -1):  # last occurrence = the assistant turn
            if seq[j:j + len(ans)] == ans:  # +1: the <end_of_turn> after the answer, so generation stops
                labels[r, j:j + len(ans) + 1] = ids[r, j:j + len(ans) + 1]
                break
    return inputs, labels


def run_task_gemma(task, task_cfg, config, args, device):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    root = os.path.join(config["data_dir"], task)
    keep = lambda im: im  # noqa: E731  (PIL images; the processor resizes)
    train_ds = ListDataset(root, "train.txt" if args.fgvc else config["train_file"], keep)
    test_ds = ListDataset(root, config["test_file"], keep)
    num_classes = max(train_ds.num_classes, test_ds.num_classes)
    names = class_names(root, task, num_classes)
    question = prompt(names)
    print(f"  {task}: train {len(train_ds)} | test {len(test_ds)} | classes {num_classes} | names {names[:5]}...")

    processor = AutoProcessor.from_pretrained(config["model_name"])
    processor.tokenizer.padding_side = "left"
    torch.manual_seed(config["seed"])
    model = AutoModelForImageTextToText.from_pretrained(config["model_name"], torch_dtype=torch.bfloat16).to(device)
    total = sum(p.numel() for p in model.parameters())

    rng = np.random.default_rng(config["seed"])
    n_disc = max(1, int(len(train_ds) * config["cft_discovery_pct"] / 100))
    disc_idx = rng.choice(len(train_ds), min(n_disc, len(train_ds)), replace=False)
    sorted_nodes, nodes_map = discover(model, processor, train_ds, disc_idx, names, question, config)
    budget = args.budget if args.budget is not None else task_cfg["cft_budget"]
    selected, used = select_nodes_by_param_budget(sorted_nodes, nodes_map, total, budget)
    selected = list(selected)

    no_decay = apply_cft_gemma(model, selected, nodes_map)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    nd = {id(p) for p in no_decay}
    optimizer = torch.optim.AdamW([g for g in [
        {"params": [p for p in params if id(p) not in nd], "weight_decay": task_cfg["wd"]},
        {"params": [p for p in params if id(p) in nd], "weight_decay": 0.0}] if g["params"]], lr=task_cfg["lr"])
    bs = task_cfg["batch_size"]
    accum = max(1, math.ceil(bs / MICRO_BATCH))
    steps_per_epoch = math.ceil(len(train_ds) / bs)
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * s / total_steps)))
    test_epochs = test_epoch_set(args)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0, history = time.time(), {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ds))
        loss_sum, n_seen = 0.0, 0
        for s in range(0, len(order), bs):
            batch = order[s:s + bs]
            optimizer.zero_grad(set_to_none=True)
            for m in range(0, len(batch), MICRO_BATCH):
                mb = [int(i) for i in batch[m:m + MICRO_BATCH]]
                inputs, labels = _train_batch(processor, model, train_ds, mb, question, names)
                logits = model(**inputs).logits[:, :-1]
                tgt = labels[:, 1:]
                keep_tok = tgt != -100
                loss = F.cross_entropy(logits[keep_tok].float(), tgt[keep_tok])
                (loss * len(mb) / len(batch)).backward()
                loss_sum += loss.item() * len(mb)
                n_seen += len(mb)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
        line = f"    Ep {epoch:2d}/{args.epochs} -- Loss: {loss_sum / max(n_seen, 1):.4f}"
        if epoch in test_epochs:
            model.config.use_cache = True
            acc, f1 = evaluate(model, processor, test_ds, question, names)
            model.config.use_cache = False
            history[epoch] = {"acc": acc, "f1": f1}
            line += f" | Test: {acc:.2f}% F1: {f1:.2f}"
        print(line, flush=True)
    last = history[max(history)]
    res = {"test_history": history, "final_acc": last["acc"], "final_f1": last["f1"],
           "train_time_s": time.time() - t0,
           "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0,
           "task": task, "backbone": "gemma", "model_name": config["model_name"], "config": task_cfg,
           "epochs": args.epochs, "selected_nodes": selected,
           "used_params": used, "backbone_params": total, "budget_pct_actual": 100 * used / total,
           "train_images": len(train_ds), "test_images": len(test_ds), "class_names": names,
           "micro_batch": MICRO_BATCH, "grad_accum": accum}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{task}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"  {task}: final acc {res['final_acc']:.2f}  F1 {res['final_f1']:.2f}  "
          f"(budget {res['budget_pct_actual']:.1f}%, {len(selected)} nodes)")
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return res
