#!/usr/bin/env python3
"""Download / unpack the 5 FGVC datasets and write <out>/<task>/{train,test}.txt ("<path> <label>").

Official train/test splits, same as the ViT_FGVC_CFT notebook (Oxford Flowers: train+val for training).
  cub200          CUB_200_2011.tgz   (needs --cub-tgz: https://www.vision.caltech.edu/datasets/cub_200_2011/)
  nabirds         nabirds.tar.gz     (needs --nabirds-tgz: register at https://dl.allaboutbirds.org/nabirds)
  oxford_flowers  torchvision download
  stanford_dogs   HuggingFace dataset maurice-fp/stanford-dogs (official split)
  stanford_cars   HuggingFace dataset tanganke/stanford_cars

Usage: python scripts/prep_fgvc.py --out data/fgvc --cub-tgz CUB_200_2011.tgz --nabirds-tgz nabirds.tar.gz [--tasks ...]
"""
import argparse
import os
import tarfile

HUB = {"stanford_dogs": "maurice-fp/stanford-dogs",  # official 12000 / 8580 split (vision.stanford.edu is down)
       "stanford_cars": "tanganke/stanford_cars"}


def write(out, task, train, test):
    d = os.path.join(out, task)
    for name, rows in [("train.txt", train), ("test.txt", test)]:
        with open(os.path.join(d, name), "w") as f:
            f.writelines(f"{os.path.relpath(p, d)} {y}\n" for p, y in rows)
    print(f"{task}: train {len(train)} test {len(test)} classes {len({y for _, y in train})}")


def untar(path, dest):
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(path) as t:
        t.extractall(dest)


def birds(out, task, tgz, folder):
    """CUB-200-2011 and NABirds share the images.txt / image_class_labels.txt / train_test_split.txt layout."""
    d = os.path.join(out, task)
    root = os.path.join(d, folder)
    if not os.path.isdir(root):
        if tgz is None:
            raise SystemExit(f"{task}: pass the archive path (see the header of this script)")
        untar(tgz, d)
    read = lambda f: dict(l.split() for l in open(os.path.join(root, f)))  # noqa: E731
    paths, labels, split = read("images.txt"), read("image_class_labels.txt"), read("train_test_split.txt")
    classes = {c: i for i, c in enumerate(sorted(set(labels.values()), key=int))}  # NABirds ids are sparse
    rows = {"1": [], "0": []}
    for i, p in paths.items():
        rows[split[i]].append((os.path.join(root, "images", p), classes[labels[i]]))
    write(out, task, rows["1"], rows["0"])
    if task == "cub200":  # class names for Gemma, in label order: "001.Black_footed_Albatross" -> "Black footed Albatross"
        names = dict(l.split() for l in open(os.path.join(root, "classes.txt")))
        with open(os.path.join(d, "classes.txt"), "w") as f:
            f.writelines(names[c].split(".", 1)[1].replace("_", " ") + "\n" for c in classes)


def flowers(out):
    import torchvision
    d = os.path.join(out, "oxford_flowers")
    sets = {s: torchvision.datasets.Flowers102(d, split=s, download=True) for s in ["train", "val", "test"]}
    rows = lambda ds: [(str(p), int(y)) for p, y in zip(ds._image_files, ds._labels)]  # noqa: E731
    write(out, "oxford_flowers", rows(sets["train"]) + rows(sets["val"]), rows(sets["test"]))


def from_hub(out, task, repo):
    """Official train/test split from a HuggingFace hub copy, saved as JPEGs."""
    from datasets import load_dataset
    d = os.path.join(out, task)
    ds = load_dataset(repo)
    rows = {}
    for split in ["train", "test"]:
        rows[split] = []
        for i, s in enumerate(ds[split]):
            p = os.path.join(d, split, str(s["label"]), f"{i:05d}.jpg")
            if not os.path.exists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                s["image"].convert("RGB").save(p)
            rows[split].append((p, int(s["label"])))
    write(out, task, rows["train"], rows["test"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fgvc")
    ap.add_argument("--tasks", nargs="+", default=["cub200", "nabirds", "oxford_flowers", "stanford_dogs", "stanford_cars"])
    ap.add_argument("--cub-tgz", default=None)
    ap.add_argument("--nabirds-tgz", default=None)
    a = ap.parse_args()
    for t in a.tasks:
        if t == "cub200":
            birds(a.out, t, a.cub_tgz, "CUB_200_2011")
        elif t == "nabirds":
            birds(a.out, t, a.nabirds_tgz, "nabirds")
        elif t == "oxford_flowers":
            flowers(a.out)
        else:
            from_hub(a.out, t, HUB[t])
