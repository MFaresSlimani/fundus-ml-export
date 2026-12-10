"""PyTorch -> ONNX -> TFLite (float32 + float16)."""

from __future__ import annotations

import shutil
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch

from .spec import PreprocessSpec

OPSET = 17


@dataclass
class ExportResult:
    onnx_path: Path
    tflite_fp32: Path | None
    tflite_fp16: Path | None


def export_onnx(model: torch.nn.Module, spec: PreprocessSpec, out: Path) -> Path:
    """Uses the TorchScript exporter on purpose: onnx2tf's TF converter path mis-reads the
    weight layout of graphs from the newer torch.export-based exporter (as of torch 2.15)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, spec.channels, spec.height, spec.width)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            (dummy,),
            str(out),
            input_names=["image"],
            output_names=["vessels"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(out)))
    return out


def export_tflite(onnx_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """ONNX -> TFLite via onnx2tf (NCHW becomes NHWC, as the spec says).

    We force the TensorFlow converter backend: its fp16 file stores float16 weights and
    dequantizes them at load, so it runs on any CPU. The default "flatbuffer_direct"
    backend keeps float16 activations, which CPU kernels and older phones reject.
    """
    import onnx2tf  # heavy import, keep it local

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = onnx_path.stem
    fp32 = out_dir / f"{stem}_float32.tflite"
    fp16 = out_dir / f"{stem}_float16.tflite"
    with tempfile.TemporaryDirectory() as tmp:
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=tmp,
            tflite_backend="tf_converter",
            non_verbose=True,
            output_signaturedefs=True,
        )
        shutil.copy(Path(tmp) / f"{stem}_float32.tflite", fp32)
        shutil.copy(Path(tmp) / f"{stem}_float16.tflite", fp16)
    return fp32, fp16


def export_all(
    model: torch.nn.Module, spec: PreprocessSpec, out_dir: Path, name: str = "vessel_seg", tflite: bool = True
) -> ExportResult:
    onnx_path = export_onnx(model, spec, out_dir / f"{name}.onnx")
    fp32 = fp16 = None
    if tflite:
        fp32, fp16 = export_tflite(onnx_path, out_dir)
    return ExportResult(onnx_path, fp32, fp16)
