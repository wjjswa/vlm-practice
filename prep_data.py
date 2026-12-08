"""Stage 0: build train/test manifests from CASIA v2.

Expected inputs (the common CASIA v2 layout plus a ground-truth mask folder):
  --au_dir  folder of authentic images (Au_*.jpg)
  --tp_dir  folder of tampered images  (Tp_*.jpg / .tif)
  --gt_dir  folder of binary masks, named <tampered_stem>_gt.png (or <tampered_stem>.png)

For each image we store a working copy (max side --max_side) that the model sees, and keep the path to the
original file for the forensic tools. Boxes = bounding rectangles of mask connected components
(components smaller than 100 px or 0.05% of the image are dropped, as in the paper), in working coordinates.
"""
import argparse
import os
import random

import numpy as np
from PIL import Image
from scipy import ndimage

from common import write_jsonl
from tools import resize_max

EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".bmp"}


def list_images(d):
    return sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in EXTS)


def mask_index(gt_dir):
    idx = {}
    for f in list_images(gt_dir):
        stem = os.path.splitext(f)[0]
        key = stem[:-3] if stem.endswith("_gt") else stem
        idx[key] = os.path.join(gt_dir, f)
    return idx


def mask_to_boxes(mask_path, orig_size, scale, max_boxes=3):
    m = Image.open(mask_path).convert("L")
    if m.size != orig_size:
        m = m.resize(orig_size, Image.NEAREST)
    m = np.asarray(m) > 127
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    min_area = max(100, 0.0005 * m.size)
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        area = int((lab[sl] == i).sum())
        if area >= min_area:
            comps.append((area, sl))
    comps.sort(key=lambda c: -c[0])
    boxes = []
    for _, sl in comps[:max_boxes]:
        y1, y2, x1, x2 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        b = [int(round(x1 * scale)), int(round(y1 * scale)), int(round(x2 * scale)), int(round(y2 * scale))]
        if b[2] > b[0] and b[3] > b[1]:
            boxes.append(b)
    return boxes


def make_item(path, fake, mask_path, out_img_dir, max_side):
    im = Image.open(path).convert("RGB")
    orig_size = im.size
    work, scale = resize_max(im, max_side)
    image_id = os.path.splitext(os.path.basename(path))[0]
    boxes = mask_to_boxes(mask_path, orig_size, scale) if fake else []
    if fake and not boxes:
        return None
    wpath = os.path.join(out_img_dir, image_id + ".png")
    work.save(wpath)
    return {"id": image_id, "orig": os.path.abspath(path), "image": os.path.abspath(wpath),
            "size": list(work.size), "scale": scale, "fake": fake, "boxes": boxes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--au_dir", required=True)
    ap.add_argument("--tp_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_side", type=int, default=512)
    ap.add_argument("--n_train", type=int, default=1000, help="per class")
    ap.add_argument("--n_test", type=int, default=150, help="per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    img_dir = os.path.join(a.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    masks = mask_index(a.gt_dir)

    tp = [f for f in list_images(a.tp_dir) if os.path.splitext(f)[0] in masks]
    au = list_images(a.au_dir)
    print(f"tampered with masks: {len(tp)}   authentic: {len(au)}")
    random.shuffle(tp)
    random.shuffle(au)

    def build(files, d, fake, n):
        items = []
        for f in files:
            if len(items) >= n:
                break
            stem = os.path.splitext(f)[0]
            it = make_item(os.path.join(d, f), fake, masks.get(stem), img_dir, a.max_side)
            if it:
                items.append(it)
        return items

    need = a.n_train + a.n_test
    fakes = build(tp, a.tp_dir, True, need)
    reals = build(au, a.au_dir, False, need)
    train = fakes[:a.n_train] + reals[:a.n_train]
    test = fakes[a.n_train:need] + reals[a.n_train:need]
    random.shuffle(train)
    random.shuffle(test)
    write_jsonl(os.path.join(a.out_dir, "manifest_train.jsonl"), train)
    write_jsonl(os.path.join(a.out_dir, "manifest_test.jsonl"), test)
    print(f"train: {len(train)}  test: {len(test)}  ->  {a.out_dir}")


if __name__ == "__main__":
    main()
