"""Stage 2: turn probe scores into tool-calling trajectories (paper Sec. 3.3, Eq. 1-2).

For every training image:
  1. ISR: if no probe (including the no-tool one) reaches tau, drop the image (it can't be learned).
  2. Gain-driven selection: keep tool t if score_t > max(score_none, tau); rank kept tools by score.
  3. Multi-trajectory synthesis from the ranked list (K = 2):
        []            no tool -> answer        (see --paper_mode)
        [t1], [t2]    one tool -> answer
        [t1, t2]      both, in ranked order -> answer
        [t1, zoom_in] fake images only: zoom into the region t1's probe detected -> answer
  The final answer is always written from the LABEL.

Two deliberate differences from the paper, both about "the evidence must support the answer":
  * The no-tool path is only added if the no-tool probe actually got the image right
    (the paper always adds it, which teaches "answer precisely without evidence"). --paper_mode restores it.
  * The zoom region comes from the probe's own detection (something a model could see), not from the label.
"""
import argparse
import collections
import os

from common import answer_text, hungarian_iou, read_jsonl, write_jsonl
from tools import pad_box, run_tool, tool_map_path

TOOLS = ["ela", "fft"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--paper_mode", action="store_true", help="always include the no-tool trajectory")
    ap.add_argument("--no_zoom", action="store_true")
    a = ap.parse_args()

    cache = os.path.join(a.data_dir, "tool_cache")
    items = {it["id"]: it for it in read_jsonl(os.path.join(a.data_dir, "manifest_train.jsonl"))}
    scores = {t: {r["id"]: r for r in read_jsonl(os.path.join(a.data_dir, f"probe_scores_{t}.jsonl"))}
              for t in ["none"] + TOOLS}

    trajs, removed, kinds = [], collections.Counter(), collections.Counter()
    for iid, it in items.items():
        if iid not in scores["none"]:
            continue
        P = {t: scores[t][iid]["score"] for t in ["none"] + TOOLS}
        label_kind = "fake" if it["fake"] else "real"

        if max(P.values()) < a.tau:                                   # 1. ISR
            removed[label_kind] += 1
            continue

        valid = sorted([t for t in TOOLS if P[t] > max(P["none"], a.tau)], key=lambda t: -P[t])[:a.K]   # 2.

        paths = []                                                    # 3. MTS
        if a.paper_mode or P["none"] >= a.tau:
            paths.append([])
        paths += [[t] for t in valid]
        if len(valid) >= 2:
            paths.append(valid[:2])
        if it["fake"] and valid and not a.no_zoom:
            det = scores[valid[0]][iid]["pred_boxes"]
            if det and hungarian_iou(det, it["boxes"]) > a.tau:
                biggest = max(det, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                paths.append([valid[0], ("zoom_in", pad_box(biggest, it["size"]))])

        for path in paths:
            steps, ok = [], True
            for s in path:
                if isinstance(s, tuple):                                 # zoom step with a region
                    bbox = s[1]
                    img, err = run_tool("zoom_in", {"bbox": bbox}, it, cache)
                    if err:
                        ok = False
                        break
                    p = os.path.join(cache, "zoom_in", f"{iid}_{'_'.join(map(str, bbox))}.png")
                    img.save(p)
                    steps.append({"name": "zoom_in", "arguments": {"bbox": bbox}, "result_image": p})
                else:
                    steps.append({"name": s, "arguments": {}, "result_image": tool_map_path(cache, iid, s)})
            if not ok:
                continue
            kind = "+".join(st["name"] for st in steps) or "no_tool"
            kinds[(label_kind, kind)] += 1
            trajs.append({"id": iid, "image": it["image"], "size": it["size"], "steps": steps,
                          "answer": answer_text(it["fake"], it["boxes"]), "kind": kind})

    write_jsonl(os.path.join(a.data_dir, "trajectories.jsonl"), trajs)
    kept = len({t["id"] for t in trajs})
    print(f"images kept: {kept}   removed by ISR: {dict(removed)}   trajectories: {len(trajs)}")
    for (lab, kind), n in sorted(kinds.items()):
        print(f"  {lab:4}  {kind:14} {n}")


if __name__ == "__main__":
    main()
