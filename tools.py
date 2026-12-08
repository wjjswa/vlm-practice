"""The forensic toolbox: ELA, FFT high-frequency map, Zoom-In.

ELA and FFT are computed on the ORIGINAL file (full resolution, original compression history),
then the map is resized to the model's working size. Resizing first would destroy the traces.
Boxes everywhere are in the working-size coordinate system (the resized image the model sees).
"""
import io
import os

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def resize_max(img, max_side):
    w, h = img.size
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    return img, s


def colorize(heat):
    """heat in [0,1] (H,W) -> jet-like RGB PIL image."""
    h = np.clip(heat, 0, 1)
    r = np.clip(1.5 - np.abs(4 * h - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * h - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * h - 1), 0, 1)
    return Image.fromarray((np.stack([r, g, b], -1) * 255).astype(np.uint8))


def _normalise(x, pct=99.5):
    v = np.percentile(x, pct)
    return np.clip(x / v, 0, 1) if v > 0 else np.zeros_like(x)


def ela_map(orig_path, quality=90):
    im = Image.open(orig_path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    re = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(im, np.int16) - np.asarray(re, np.int16)).astype(np.float32).max(axis=2)
    diff = uniform_filter(diff, size=3)                     # light smoothing so the map reads as regions
    return colorize(_normalise(diff))


def fft_map(orig_path, cutoff=0.15, window=15):
    """Spatial map of high-frequency energy: high-pass in the Fourier domain, back to pixels, local energy."""
    g = np.asarray(Image.open(orig_path).convert("L"), np.float32)
    h, w = g.shape
    F = np.fft.fftshift(np.fft.fft2(g - g.mean()))
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    F[r < cutoff] = 0                                       # remove low frequencies
    hp = np.real(np.fft.ifft2(np.fft.ifftshift(F)))
    energy = np.sqrt(uniform_filter(hp ** 2, size=window))
    return colorize(_normalise(energy))


def zoom_crop(orig_path, bbox, scale, size, max_side=512, min_side=16):
    """bbox in working coordinates -> crop from the original file (no interpolation unless the crop is huge).

    Returns (image, None) or (None, error_text).
    """
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, int) for v in bbox)):
        return None, "error: bbox must be a list of 4 integers [x1, y1, x2, y2]"
    x1, y1, x2, y2 = bbox
    W, H = size
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
        return None, f"error: bbox must satisfy 0<=x1<x2<={W} and 0<=y1<y2<={H}"
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None, f"error: bbox must be at least {min_side}x{min_side} pixels"
    im = Image.open(orig_path).convert("RGB")
    ox1, oy1, ox2, oy2 = (int(round(v / scale)) for v in (x1, y1, x2, y2))
    crop = im.crop((ox1, oy1, ox2, oy2))
    crop, _ = resize_max(crop, max_side)
    return crop, None


def tool_map_path(cache_dir, image_id, tool):
    return os.path.join(cache_dir, tool, image_id + ".png")


def run_tool(name, arguments, item, cache_dir):
    """Execute one tool call for a manifest item. Returns (image or None, error_text or None).

    ELA/FFT maps are read from the cache written by make_tool_maps.py (computed if missing).
    """
    if name not in ("ela", "fft", "zoom_in"):
        return None, f"error: unknown tool {name}"
    if arguments is None or not isinstance(arguments, dict):
        return None, "error: arguments must be a JSON object"
    size = tuple(item["size"])
    if name in ("ela", "fft"):
        p = tool_map_path(cache_dir, item["id"], name)
        if os.path.exists(p):
            return Image.open(p).convert("RGB"), None
        m = ela_map(item["orig"]) if name == "ela" else fft_map(item["orig"])
        return m.resize(size, Image.BILINEAR), None
    if "bbox" not in arguments:
        return None, "error: zoom_in needs a bbox argument"
    return zoom_crop(item["orig"], arguments["bbox"], item["scale"], size)


def pad_box(box, size, frac=0.25, min_side=32):
    """Expand a box by frac on each side (used to turn a coarse detection into a zoom region)."""
    x1, y1, x2, y2 = box
    W, H = size
    pw, ph = max((x2 - x1) * frac, min_side / 2), max((y2 - y1) * frac, min_side / 2)
    return [int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))]
