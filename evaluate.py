"""Stage 5: evaluate any checkpoint with the same agent loop used in deployment.

Examples
  python evaluate.py --data_dir D --model Qwen/Qwen2.5-VL-3B-Instruct --name base
  python evaluate.py --data_dir D --model runs/sft/merged --name sft
  python evaluate.py --data_dir D --model runs/sft/merged --adapter runs/grpo/adapter_step150 --name grpo

Metrics (layered, as discussed):
  format_ok       final answer parses
  acc / f1_fake   real-vs-fake detection
  box_iou         mean Hungarian IoU on fake images (0 if missed)
  iou>0.5         fraction of fake images localised well
  tool_calls      mean tool calls per image, and per-tool usage rates (real vs fake)
  tool_errors     fraction of calls that failed (bad name/arguments)
  hallucinated    fraction of images where the model wrote its own <tool_response>
"""
import argparse
import collections
import json
import os
import statistics

from common import hungarian_iou, parse_answer, read_jsonl
from vlm import Tokens, load, run_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_items", type=int, default=0)
    a = ap.parse_args()

    cache = os.path.join(a.data_dir, "tool_cache")
    items = read_jsonl(os.path.join(a.data_dir, f"manifest_{a.split}.jsonl"))
    if a.max_items:
        items = items[:a.max_items]
    model, processor = load(a.model, adapter=a.adapter)
    model.eval()
    toks = Tokens(processor)

    rows = []
    for i, it in enumerate(items):
        ro = run_agent(model, processor, toks, it, cache, sample=False)
        pred = parse_answer(ro["final"])
        rows.append({"id": it["id"], "fake": it["fake"], "final": ro["final"], "calls": ro["calls"],
                     "hallucinated": ro["hallucinated"],
                     "pred_fake": pred["fake"] if pred else None,
                     "iou": hungarian_iou(pred["boxes"], it["boxes"]) if (pred and it["fake"]) else 0.0})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(items)}", flush=True)

    n = len(rows)
    fakes = [r for r in rows if r["fake"]]
    reals = [r for r in rows if not r["fake"]]
    tp = sum(r["pred_fake"] is True for r in fakes)
    fp = sum(r["pred_fake"] is True for r in reals)
    fn = len(fakes) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    calls = [c for r in rows for c in r["calls"]]

    def usage(subset):
        cnt = collections.Counter()
        for r in subset:
            for name in {c["name"] for c in r["calls"]}:
                cnt[name] += 1
        return {k: round(v / max(1, len(subset)), 3) for k, v in cnt.items()}

    m = {"name": a.name, "n": n,
         "format_ok": sum(r["pred_fake"] is not None for r in rows) / n,
         "acc": (tp + sum(r["pred_fake"] is False for r in reals)) / n,
         "f1_fake": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
         "box_iou": statistics.mean(r["iou"] for r in fakes) if fakes else 0.0,
         "iou>0.5": sum(r["iou"] > 0.5 for r in fakes) / max(1, len(fakes)),
         "tool_calls": statistics.mean(len(r["calls"]) for r in rows),
         "tool_errors": sum(c["error"] is not None for c in calls) / max(1, len(calls)),
         "hallucinated": sum(r["hallucinated"] for r in rows) / n,
         "usage_real": usage(reals), "usage_fake": usage(fakes)}

    os.makedirs("results", exist_ok=True)
    with open(f"results/{a.name}_{a.split}.json", "w") as f:
        json.dump(m, f, indent=1)
    with open(f"results/{a.name}_{a.split}_samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
