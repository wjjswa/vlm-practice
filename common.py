"""Shared pieces: prompt format, conversation rendering, answer parsing, rewards, IO helpers.

No torch here, so this file can be tested on any machine.

Conversation format (Qwen chat style, rendered by us so we control every token):

  <|im_start|>system\n{SYSTEM}<|im_end|>\n
  <|im_start|>user\n<image>{question}<|im_end|>\n
  <|im_start|>assistant\n<tool_call>\n{"name": "ela", "arguments": {}}\n</tool_call><|im_end|>\n   <- learned
  <|im_start|>user\n<tool_response>\n<image>\n</tool_response><|im_end|>\n                      <- tool result (input)
  <|im_start|>assistant\n<answer>fake, (x1,y1),(x2,y2)</answer><|im_end|>\n                      <- learned
"""
import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

IMG = "<|vision_start|><|image_pad|><|vision_end|>"   # Qwen-VL image placeholder; the processor expands it

TOOL_SPECS = [
    {"name": "ela",
     "description": "Error Level Analysis: re-compresses the image and shows where compression error differs. "
                    "Regions with a different compression history look brighter than their surroundings.",
     "parameters": {}},
    {"name": "fft",
     "description": "High-frequency energy map: shows where fine-grained high-frequency energy is unusual, "
                    "e.g. resampling or interpolation traces from pasting or resizing.",
     "parameters": {}},
    {"name": "zoom_in",
     "description": "Crop a region at full resolution to inspect edges and textures.",
     "parameters": {"bbox": "[x1, y1, x2, y2] integer pixel coordinates in the image"}},
]
TOOL_NAMES = [t["name"] for t in TOOL_SPECS]

SYSTEM = (
    "You are an image-forensics assistant. Decide whether an image is real or fake. "
    "If it is fake, localize the edited regions.\n\n"
    "# Tools\n"
    "You may call one function per turn. Function signatures are inside <tools></tools>:\n<tools>\n"
    + "\n".join(json.dumps(t) for t in TOOL_SPECS)
    + "\n</tools>\n"
    "To call a function, reply with only:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n"
    "When you are done, reply with <answer>real</answer> or <answer>fake, (x1,y1),(x2,y2)</answer>; "
    "separate several boxes with \"; \"."
)


def question(w, h):
    return f"The image is {w}x{h} pixels. Is this image real or fake? If fake, give the tampered regions as boxes."


# ---------------------------------------------------------------- answer format

BOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def answer_text(fake, boxes):
    if not fake:
        return "<answer>real</answer>"
    return "<answer>fake, " + "; ".join(f"({x1},{y1}),({x2},{y2})" for x1, y1, x2, y2 in boxes) + "</answer>"


def tool_call_text(name, arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


def parse_answer(text):
    """Returns {"fake": bool, "boxes": [...]} or None if there is no well-formed answer."""
    m = ANSWER_RE.search(text or "")
    if not m:
        return None
    body = m.group(1).strip().lower()
    if body.startswith("real"):
        return {"fake": False, "boxes": []}
    if body.startswith("fake"):
        boxes = []
        for b in BOX_RE.findall(body):
            x1, y1, x2, y2 = (int(v) for v in b)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        return {"fake": True, "boxes": boxes}
    return None


def parse_tool_call(text):
    m = TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    try:
        call = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {"name": None, "arguments": None, "error": "invalid JSON"}
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = None
    return {"name": call.get("name"), "arguments": args}


# ---------------------------------------------------------------- boxes and scores

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def hungarian_iou(pred, gt):
    """IoU of the optimal one-to-one matching between predicted and ground-truth boxes.

    The paper averages over matched pairs only. That leaves a loophole: extra wrong boxes are never
    penalised, so RL can learn to spam boxes. Here we divide by max(#pred, #gt), so every unmatched box
    (missed or extra) counts as IoU 0.
    """
    if not pred or not gt:
        return 0.0
    cost = np.array([[1.0 - iou(p, g) for g in gt] for p in pred])
    rows, cols = linear_sum_assignment(cost)
    return float(sum(1.0 - cost[r, c] for r, c in zip(rows, cols)) / max(len(pred), len(gt)))


def sample_score(pred, label):
    """Probe score used for gain-driven tool selection: IoU for fake images, correctness for real ones."""
    if pred is None:
        return 0.0
    if not label["fake"]:
        return 1.0 if not pred["fake"] else 0.0
    if not pred["fake"]:
        return 0.0
    return hungarian_iou(pred["boxes"], label["boxes"])


def reward(final_text, label, used_tool, w_cls=1.0, w_loc=2.0, w_tool=0.5, tau=0.5):
    """Paper's reward: R = 1.0*R_cls + 2.0*R_loc + 0.5*R_tool. Returns (total, parts)."""
    pred = parse_answer(final_text)
    if pred is None:
        return 0.0, {"cls": 0.0, "loc": 0.0, "tool": 0.0, "format_ok": 0.0}
    if label["fake"]:
        r_cls = float(pred["fake"] and len(pred["boxes"]) > 0)       # fake must come with a box
        r_loc = hungarian_iou(pred["boxes"], label["boxes"]) if pred["fake"] else 0.0
        good = r_loc > tau
    else:
        r_cls = float(not pred["fake"])
        r_loc = 0.0
        good = r_cls > 0
    r_tool = float(used_tool and good)
    total = w_cls * r_cls + w_loc * r_loc + w_tool * r_tool
    return total, {"cls": r_cls, "loc": r_loc, "tool": r_tool, "format_ok": 1.0}


# ---------------------------------------------------------------- rendering

def render(turns, add_generation_prompt=False):
    """turns: list of {"role": "system"|"user"|"assistant"|"tool", "text": str, "images": [img, ...]}.

    Each image in a turn is placed as one IMG placeholder at the position of "{img}" in the text,
    or at the start of the text if there is no "{img}" marker.
    Returns (text, images_in_order).
    """
    out, images = [], []
    for t in turns:
        imgs = t.get("images") or []
        body = t.get("text", "")
        if imgs:
            if "{img}" in body:
                for im in imgs:
                    body = body.replace("{img}", IMG, 1)
            else:
                body = IMG * len(imgs) + body
            images.extend(imgs)
        role = "user" if t["role"] == "tool" else t["role"]
        if t["role"] == "tool":
            body = "<tool_response>\n" + body + "\n</tool_response>"
        out.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out), images


def trajectory_turns(traj, load_image):
    """Turn a stored trajectory into chat turns. load_image(path) -> image object."""
    turns = [{"role": "system", "text": SYSTEM},
             {"role": "user", "text": question(*traj["size"]), "images": [load_image(traj["image"])]}]
    for step in traj["steps"]:
        turns.append({"role": "assistant", "text": tool_call_text(step["name"], step["arguments"])})
        if step.get("result_image"):
            turns.append({"role": "tool", "text": "", "images": [load_image(step["result_image"])]})
        else:
            turns.append({"role": "tool", "text": step.get("result_text", "")})
    turns.append({"role": "assistant", "text": traj["answer"]})
    return turns


# ---------------------------------------------------------------- loss mask without torch

def assistant_mask_from_ids(ids, im_start_id, im_end_id, header_ids):
    """1 for tokens the assistant wrote (content + its <|im_end|>), 0 elsewhere.

    ids: list of token ids. header_ids: token ids of "assistant\\n".
    """
    mask = [0] * len(ids)
    n, h = len(ids), len(header_ids)
    i = 0
    while i < n:
        if ids[i] == im_start_id and ids[i + 1:i + 1 + h] == header_ids:
            j = i + 1 + h
            while j < n:
                mask[j] = 1
                if ids[j] == im_end_id:
                    break
                j += 1
            i = j + 1
        else:
            i += 1
    return mask


# ---------------------------------------------------------------- io

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
