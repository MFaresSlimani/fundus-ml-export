"""Check that exported models give the same answer as PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .preprocess import to_nchw


@dataclass
class Parity:
    backend: str
    max_abs_diff: float
    mask_agreement: float  # share of pixels with the same binary label at the threshold
    dice_vs_torch: float


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * inter / total)


def compare(ref: np.ndarray, other: np.ndarray, backend: str, threshold: float) -> Parity:
    """Both arrays are probabilities in NCHW."""
    ma, mb = ref >= threshold, other >= threshold
    return Parity(
        backend=backend,
        max_abs_diff=float(np.abs(ref - other).max()),
        mask_agreement=float((ma == mb).mean()),
        dice_vs_torch=_dice(ma, mb),
    )


def run_torch(model: torch.nn.Module, x_nhwc: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(to_nchw(x_nhwc))).numpy()


def run_onnx(path: Path, x_nhwc: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: to_nchw(x_nhwc)})[0]


def run_tflite(path: Path, x_nhwc: np.ndarray) -> np.ndarray:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter  # type: ignore[no-redef]

    interp = Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    interp.set_tensor(inp["index"], x_nhwc.astype(inp["dtype"]))
    interp.invoke()
    y = interp.get_tensor(out["index"])
    return to_nchw(y) if y.shape[-1] == 1 and y.ndim == 4 else y
