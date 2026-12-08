"""Model-side helpers: loading Qwen-VL, LoRA targets, encoding a conversation, loss mask,
generation, per-token log-probs, and the agent loop (model writes a tool call -> Python runs it -> repeat).
"""
import os

import torch
from PIL import Image
from transformers import AutoProcessor

from common import (SYSTEM, assistant_mask_from_ids, parse_tool_call, question, render)
from tools import run_tool

# LoRA target regexes (peft matches them with re.fullmatch against full module names).
# Language-model linear layers: any of these names NOT inside the vision tower.
LLM_LORA = r"(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
# Vision tower (ViT blocks) + patch merger (the "aligner"/projector in Qwen-VL).
VIS_LORA = r".*visual.*\.(qkv|attn\.proj|gate_proj|up_proj|down_proj|fc1|fc2|mlp\.0|mlp\.2)"
BOTH_LORA = f"(?:{LLM_LORA})|(?:{VIS_LORA})"


def pick_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32          # older GPUs (V100/T4): fp32 is slower but safe; fp16 training is fragile


def model_class(model_path):
    from transformers import AutoConfig
    mtype = AutoConfig.from_pretrained(model_path).model_type
    if mtype == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration
        return Qwen2_5_VLForConditionalGeneration
    if mtype == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration
        return Qwen2VLForConditionalGeneration
    from transformers import AutoModelForImageTextToText      # e.g. Qwen3-VL with a newer transformers
    return AutoModelForImageTextToText


def load(model_path, max_pixels=None, min_pixels=32 * 32, adapter=None):
    # Fewer pixels per image = fewer image tokens = less memory. Lower FVCR_MAX_PIXELS if you hit OOM.
    max_pixels = max_pixels or int(os.environ.get("FVCR_MAX_PIXELS", 512 * 512))
    processor = AutoProcessor.from_pretrained(model_path, min_pixels=min_pixels, max_pixels=max_pixels)
    model = model_class(model_path).from_pretrained(model_path, torch_dtype=pick_dtype()).to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


def add_lora(model, target, r=16, alpha=32, dropout=0.0, grad_ckpt=True):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=target, bias="none"))
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


class Tokens:
    """Special-token ids we need for masking and stopping."""

    def __init__(self, processor):
        tok = processor.tokenizer
        self.im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.header = tok.encode("assistant\n", add_special_tokens=False)


def encode(processor, text, images):
    inputs = processor(text=[text], images=images or None, return_tensors="pt")
    return {k: v.to("cuda") for k, v in inputs.items()}


def assistant_mask(inputs, toks):
    ids = inputs["input_ids"][0].tolist()
    m = assistant_mask_from_ids(ids, toks.im_start, toks.im_end, toks.header)
    return torch.tensor(m, device=inputs["input_ids"].device, dtype=torch.bool)


def sft_labels(inputs, mask):
    labels = inputs["input_ids"].clone()
    labels[0, ~mask] = -100
    return labels


def masked_logprobs(model, inputs, mask):
    """log p(token) for every token the assistant wrote. Position t's logits predict token t+1."""
    logits = model(**inputs).logits[0, :-1]
    targets = inputs["input_ids"][0, 1:]
    m = mask[1:]
    lp = torch.log_softmax(logits[m].float(), dim=-1)
    return lp.gather(-1, targets[m].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def generate(model, processor, toks, turns, sample=False, temperature=1.0, max_new_tokens=96):
    text, images = render(turns, add_generation_prompt=True)
    inputs = encode(processor, text, images)
    # Override the model's default generation config (Qwen-VL ships near-greedy top_k/top_p and a
    # repetition penalty). For RL we want plain sampling from the model's own distribution.
    kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, eos_token_id=[toks.im_end, toks.eot],
                         pad_token_id=toks.eot, use_cache=True, repetition_penalty=1.0, **kw)
    new = out[0, inputs["input_ids"].shape[1]:]
    s = processor.tokenizer.decode(new, skip_special_tokens=False)
    for stop in ("<|im_end|>", "<|endoftext|>"):
        s = s.split(stop)[0]
    return s.strip()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def run_agent(model, processor, toks, item, cache_dir, sample=False, temperature=1.0, max_calls=3):
    """The inference loop. Returns the full conversation (with images) and what happened."""
    turns = [{"role": "system", "text": SYSTEM},
             {"role": "user", "text": question(*item["size"]), "images": [load_rgb(item["image"])]}]
    calls, hallucinated = [], False
    for _ in range(max_calls + 1):
        out = generate(model, processor, toks, turns, sample=sample, temperature=temperature)
        if "<tool_response>" in out:            # the model invented a tool result instead of stopping
            hallucinated = True
        turns.append({"role": "assistant", "text": out})
        call = parse_tool_call(out)
        if call is None:
            return {"turns": turns, "final": out, "calls": calls, "hallucinated": hallucinated}
        if len(calls) == max_calls:
            break
        img, err = run_tool(call["name"], call["arguments"], item, cache_dir)
        calls.append({"name": call["name"], "arguments": call["arguments"], "error": err})
        if img is not None:
            turns.append({"role": "tool", "text": "", "images": [img]})
        else:
            turns.append({"role": "tool", "text": err})
    return {"turns": turns, "final": "", "calls": calls, "hallucinated": hallucinated}
