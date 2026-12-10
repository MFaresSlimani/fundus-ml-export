"""Reference preprocessing. The Dart implementation in the app must match this byte for byte.

Steps:
1. Convert to RGB.
2. Resize so the longer side fits the target (bilinear), keeping aspect ratio.
3. Pad to the target size, centered, with ``pad_value``.
4. Scale to [0, 1], then normalize per channel with mean/std.

Returns float32 NHWC. Use ``to_nchw`` for PyTorch/ONNX.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .spec import PreprocessSpec


def letterbox(img: Image.Image, spec: PreprocessSpec) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize keeping aspect ratio and pad to spec size. Returns image and (left, top, new_w, new_h)."""
    img = img.convert("RGB")
    if not spec.keep_aspect:
        return img.resize((spec.width, spec.height), Image.BILINEAR), (0, 0, spec.width, spec.height)
    w, h = img.size
    ratio = min(spec.width / w, spec.height / h)
    # floor(x + 0.5), not round(): Python rounds half to even, Dart rounds half away from zero.
    new_w, new_h = max(1, int(w * ratio + 0.5)), max(1, int(h * ratio + 0.5))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (spec.width, spec.height), (spec.pad_value,) * 3)
    left, top = (spec.width - new_w) // 2, (spec.height - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas, (left, top, new_w, new_h)


def preprocess(img: Image.Image, spec: PreprocessSpec) -> np.ndarray:
    """Return a (1, H, W, C) float32 array."""
    boxed, _ = letterbox(img, spec)
    arr = np.asarray(boxed, dtype=np.float32) / spec.scale
    arr = (arr - np.asarray(spec.mean, np.float32)) / np.asarray(spec.std, np.float32)
    return arr[None, ...].astype(np.float32)


def to_nchw(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def to_nhwc(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1))
