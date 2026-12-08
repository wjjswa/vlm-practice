"""Stage 1: probe models ("lightweight tool-specific fine-tuning" in the paper).

One run per --tool in {none, ela, fft}:
  * input = working image (+ that tool's map), target = the label answer (no reasoning, no tool calls)
  * LoRA on the vision tower + merger only; the LLM is frozen (paper: ViT + aligner trainable, LLM frozen;
    the paper tunes them fully, we use LoRA to fit one GPU)
  * then the probe answers every TRAIN image, and we store a per-image score:
    IoU (Hungarian) for fake images, 1/0 correctness for real ones.
These scores drive tool selection in build_trajectories.py. The probes are thrown away afterwards.

Zoom-In has no probe here: it needs a region argument, so in this mini version it is only used as a
follow-up step whose region comes from an earlier tool's detection (see build_trajectories.py).
"""
import argparse
import json
import os
import random
import time

import torch

from common import answer_text, parse_answer, read_jsonl, render, sample_score
from tools import tool_map_path
from vlm import Tokens, VIS_LORA, add_lora, assistant_mask, encode, generate, load, load_rgb, sft_labels

TOOL_DESC = {"ela": "its Error Level Analysis map (bright = different compression history)",
             "fft": "its high-frequency energy map (bright = unusual fine detail, e.g. resampling)"}


def probe_turns(item, tool, cache_dir, with_answer):
    w, h = item["size"]
    images = [load_rgb(item["image"])]
    text = f"{{img}}The image is {w}x{h} pixels."
    if tool != "none":
        images.append(load_rgb(tool_map_path(cache_dir, item["id"], tool)))
        text += f" {{img}}The second image is {TOOL_DESC[tool]}."
    text += (" Is the first image real or fake? If fake, give the tampered regions. Answer only with "
             "<answer>real</answer> or <answer>fake, (x1,y1),(x2,y2)</answer>.")
    turns = [{"role": "system", "text": "You are an image-forensics assistant."},
             {"role": "user", "text": text, "images": images}]
    if with_answer:
        turns.append({"role": "assistant", "text": answer_text(item["fake"], item["boxes"])})
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tool", choices=["none", "ela", "fft"], required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_items", type=int, default=0, help="debug: use only N training images")
    a = ap.parse_args()

    cache = os.path.join(a.data_dir, "tool_cache")
    items = read_jsonl(os.path.join(a.data_dir, "manifest_train.jsonl"))
    if a.max_items:
        items = items[:a.max_items]

    model, processor = load(a.model)
    toks = Tokens(processor)
    model = add_lora(model, VIS_LORA, r=a.r, alpha=2 * a.r)      # vision side only
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    # ---- train
    model.train()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        random.shuffle(items)
        for i, it in enumerate(items):
            text, imgs = render(probe_turns(it, a.tool, cache, with_answer=True))
            inputs = encode(processor, text, imgs)
            loss = model(**inputs, labels=sft_labels(inputs, assistant_mask(inputs, toks))).loss / a.grad_accum
            loss.backward()
            if (i + 1) % a.grad_accum == 0:
                opt.step(); opt.zero_grad(); step += 1
                if step % 20 == 0:
                    print(f"[{a.tool}] ep {ep} step {step} loss {loss.item() * a.grad_accum:.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
        opt.step(); opt.zero_grad()

    # ---- score every training image with this probe
    model.eval()
    rows = []
    for i, it in enumerate(items):
        out = generate(model, processor, toks, probe_turns(it, a.tool, cache, with_answer=False))
        pred = parse_answer(out)
        rows.append({"id": it["id"], "pred": out,
                     "pred_boxes": pred["boxes"] if pred else [],
                     "score": sample_score(pred, it)})
        if (i + 1) % 100 == 0:
            print(f"[{a.tool}] scored {i + 1}/{len(items)}  mean score {sum(r['score'] for r in rows) / len(rows):.3f}",
                  flush=True)
    out_path = os.path.join(a.data_dir, f"probe_scores_{a.tool}.jsonl")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[{a.tool}] mean score {sum(r['score'] for r in rows) / len(rows):.3f} -> {out_path}")


if __name__ == "__main__":
    main()
