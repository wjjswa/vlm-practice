"""Stage 4: GRPO on top of the SFT model (paper Sec. 3.4, Eq. 4-7).

Each step:
  1. pick B training images
  2. rollout: the current model answers each image G times with sampling; tools are REALLY executed
  3. reward = 1.0*R_cls + 2.0*R_loc + 0.5*R_tool   (from the labels)
  4. advantage = (r - mean_group) / std_group; groups where all G rewards are equal carry no signal -> skipped
  5. loss on assistant tokens only:  -A * ratio (clipped)  +  beta * KL(current || SFT reference)
     We do one update per batch of rollouts, so ratio = exp(lp - lp.detach()) = 1 in value but carries the
     policy gradient; clipping only matters if you reuse rollouts for several updates.
  6. update the LLM's LoRA. Vision tower and merger stay frozen (paper: RL trains the LLM only).
The reference model is the same network with the LoRA adapter disabled (= the merged SFT model).
"""
import argparse
import json
import os
import random
import statistics
import time

import torch

from common import read_jsonl, render, reward
from vlm import LLM_LORA, Tokens, add_lora, assistant_mask, encode, load, masked_logprobs, run_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--sft_model", required=True, help="the merged SFT model directory")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4, help="images per step")
    ap.add_argument("--G", type=int, default=4, help="rollouts per image")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--save_every", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cache = os.path.join(a.data_dir, "tool_cache")
    items = read_jsonl(os.path.join(a.data_dir, "manifest_train.jsonl"))
    model, processor = load(a.sft_model)
    toks = Tokens(processor)
    model = add_lora(model, LLM_LORA, r=a.r, alpha=2 * a.r)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    log = open(os.path.join(a.out_dir, "train_log.jsonl"), "a")

    t0 = time.time()
    for step in range(1, a.steps + 1):
        batch = random.sample(items, a.batch)

        # ---- 2-3. rollouts with the current policy, then rewards
        model.eval()
        groups = []
        for it in batch:
            group = []
            for _ in range(a.G):
                ro = run_agent(model, processor, toks, it, cache, sample=True, temperature=a.temperature)
                r, parts = reward(ro["final"], it, used_tool=len(ro["calls"]) > 0)
                group.append((ro, r, parts))
            groups.append(group)

        # ---- 4. group-relative advantages
        train_set, skipped = [], 0
        for group in groups:
            rs = [g[1] for g in group]
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            if sd < 1e-6:
                skipped += 1
                continue
            train_set += [(ro, (r - mu) / (sd + 1e-6)) for ro, r, _ in group]

        # ---- 5-6. loss and update
        model.train()
        opt.zero_grad()
        kls = []
        for ro, adv in train_set:
            text, imgs = render(ro["turns"])
            inputs = encode(processor, text, imgs)
            mask = assistant_mask(inputs, toks)
            if mask[1:].sum() == 0:
                continue
            new_lp = masked_logprobs(model, inputs, mask)
            with torch.no_grad(), model.disable_adapter():
                ref_lp = masked_logprobs(model, inputs, mask)
            ratio = torch.exp(new_lp - new_lp.detach())            # = 1 in value, carries the gradient
            pg = -ratio * adv                                      # clip is a no-op with one update per batch
            d = ref_lp - new_lp
            kl = torch.exp(d) - d - 1                              # k3 estimator, >= 0
            loss = (pg + a.beta * kl).mean() / len(train_set)
            loss.backward()
            kls.append(kl.mean().item())
        if train_set:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        # ---- logging
        flat = [g for grp in groups for g in grp]
        rec = {"step": step,
               "reward": statistics.mean(g[1] for g in flat),
               "r_cls": statistics.mean(g[2]["cls"] for g in flat),
               "r_loc": statistics.mean(g[2]["loc"] for g in flat),
               "r_tool": statistics.mean(g[2]["tool"] for g in flat),
               "format_ok": statistics.mean(g[2]["format_ok"] for g in flat),
               "tool_calls": statistics.mean(len(g[0]["calls"]) for g in flat),
               "zoom_rate": statistics.mean(any(c["name"] == "zoom_in" for c in g[0]["calls"]) for g in flat),
               "hallucinated": statistics.mean(g[0]["hallucinated"] for g in flat),
               "groups_skipped": skipped, "kl": statistics.mean(kls) if kls else 0.0,
               "sec": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)

        if step % a.save_every == 0 or step == a.steps:
            model.save_pretrained(os.path.join(a.out_dir, f"adapter_step{step}"))
    print("done")


if __name__ == "__main__":
    main()
