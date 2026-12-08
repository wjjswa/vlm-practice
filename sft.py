"""Stage 3: SFT cold start on the trajectories (paper Sec. 3.4, Eq. 3).

* Starts from the ORIGINAL base model (the probes are not reused).
* LoRA on vision tower + merger + LLM (paper: LoRA on ViT, aligner and LLM).
* Loss = cross-entropy on assistant tokens only (tool calls, answer, <|im_end|>); system prompt,
  question, images and tool results are masked with -100.
* Saves the LoRA adapter and a merged full model (GRPO starts from the merged model).
"""
import argparse
import os
import random
import time

import torch
from transformers import get_cosine_schedule_with_warmup

from common import read_jsonl, render, trajectory_turns
from vlm import BOTH_LORA, Tokens, add_lora, assistant_mask, encode, load, load_rgb, sft_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_items", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    trajs = read_jsonl(os.path.join(a.data_dir, "trajectories.jsonl"))
    if a.max_items:
        trajs = trajs[:a.max_items]
    if not trajs:
        raise SystemExit("trajectories.jsonl is empty: check probe scores, or lower --tau in build_trajectories.py")
    model, processor = load(a.model)
    toks = Tokens(processor)

    # Sanity check: print exactly which text is trained on for one multi-step trajectory.
    ex = max(trajs, key=lambda t: len(t["steps"]))
    text, imgs = render(trajectory_turns(ex, load_rgb))
    inputs = encode(processor, text, imgs)
    m = assistant_mask(inputs, toks)
    print("=== trained-on tokens of one example (should be only tool calls + answer + <|im_end|>) ===")
    print(processor.tokenizer.decode(inputs["input_ids"][0][m]))
    print(f"total tokens {m.numel()}, trained tokens {int(m.sum())}\n")

    model = add_lora(model, BOTH_LORA, r=a.r, alpha=2 * a.r)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = a.epochs * len(trajs) // a.grad_accum
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 20), max(1, total))

    model.train()
    t0, step, running = time.time(), 0, 0.0
    for ep in range(a.epochs):
        random.shuffle(trajs)
        for i, tr in enumerate(trajs):
            text, imgs = render(trajectory_turns(tr, load_rgb))
            inputs = encode(processor, text, imgs)
            loss = model(**inputs, labels=sft_labels(inputs, assistant_mask(inputs, toks))).loss
            (loss / a.grad_accum).backward()
            running += loss.item()
            if (i + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f"ep {ep} step {step}/{total} loss {running / (10 * a.grad_accum):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)", flush=True)
                    running = 0.0

    model.save_pretrained(os.path.join(a.out_dir, "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(os.path.join(a.out_dir, "merged"), safe_serialization=True)
    processor.save_pretrained(os.path.join(a.out_dir, "merged"))
    print("saved adapter and merged model to", a.out_dir)


if __name__ == "__main__":
    main()
