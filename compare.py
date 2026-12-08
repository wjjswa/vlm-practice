"""Print a before/after table from results/*.json (no GPU needed).

  python compare.py base sft grpo
"""
import json
import sys

KEYS = ["format_ok", "acc", "f1_fake", "box_iou", "iou>0.5", "tool_calls", "tool_errors", "hallucinated"]


def main():
    names = sys.argv[1:] or ["base", "sft", "grpo"]
    res = {}
    for n in names:
        try:
            res[n] = json.load(open(f"results/{n}_test.json"))
        except FileNotFoundError:
            print(f"(missing results/{n}_test.json)")
    print(f"{'metric':14}" + "".join(f"{n:>10}" for n in res))
    for k in KEYS:
        print(f"{k:14}" + "".join(f"{res[n][k]:>10.3f}" for n in res))
    for side in ("usage_real", "usage_fake"):
        print(f"\n{side} (fraction of images using each tool)")
        for n in res:
            print(f"  {n:8} {res[n][side]}")


if __name__ == "__main__":
    main()
