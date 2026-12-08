"""Stage 0b: precompute ELA and FFT maps for every image (CPU only, run once).

Maps are computed on the original file and resized to the working size, so tool outputs line up with
the coordinates the model uses.
"""
import argparse
import os
from multiprocessing import Pool

from PIL import Image

from common import read_jsonl
from tools import ela_map, fft_map, tool_map_path

def work(args):
    item, cache = args
    for tool, fn in (("ela", ela_map), ("fft", fft_map)):
        p = tool_map_path(cache, item["id"], tool)
        if not os.path.exists(p):
            fn(item["orig"]).resize(tuple(item["size"]), Image.BILINEAR).save(p)
    return item["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cache = os.path.join(a.data_dir, "tool_cache")
    for t in ("ela", "fft", "zoom_in"):
        os.makedirs(os.path.join(cache, t), exist_ok=True)
    items = []
    for split in ("train", "test"):
        items += read_jsonl(os.path.join(a.data_dir, f"manifest_{split}.jsonl"))
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, [(it, cache) for it in items]), 1):
            if i % 200 == 0:
                print(f"{i}/{len(items)}")
    print("done:", len(items), "images ->", cache)


if __name__ == "__main__":
    main()
