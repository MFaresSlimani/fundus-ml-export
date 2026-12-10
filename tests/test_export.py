import importlib.util
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from fundus_export.benchmark import random_input
from fundus_export.cli import main
from fundus_export.export import export_all
from fundus_export.model import TinyUNet, load_model
from fundus_export.spec import DEFAULT_SPEC, PreprocessSpec
from fundus_export.verify import compare, run_onnx, run_torch

HAS_TFLITE = importlib.util.find_spec("onnx2tf") is not None


@pytest.fixture
def small_spec():
    # 64x64 keeps tests fast; the real spec size is checked by the CLI run
    return replace(PreprocessSpec.load(DEFAULT_SPEC), height=64, width=64)


def test_model_outputs_probabilities():
    torch.manual_seed(0)
    with torch.no_grad():
        y = TinyUNet().eval()(torch.randn(1, 3, 64, 64))
    assert y.shape == (1, 1, 64, 64)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = TinyUNet()
    ckpt = tmp_path / "w.pt"
    torch.save({"state_dict": m.state_dict()}, ckpt)
    loaded = load_model(checkpoint=ckpt)
    for a, b in zip(m.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)


def test_bad_arch_string():
    with pytest.raises(ValueError):
        load_model(arch="no_colon_here")


def test_onnx_parity(tmp_path, small_spec):
    torch.manual_seed(0)
    model = TinyUNet().eval()
    res = export_all(model, small_spec, tmp_path, tflite=False)
    x = random_input(64, 64)
    par = compare(run_torch(model, x), run_onnx(res.onnx_path, x), "onnx", 0.5)
    assert par.max_abs_diff < 1e-4
    assert par.mask_agreement > 0.999


def test_compare_detects_mismatch():
    a = np.zeros((1, 1, 4, 4), np.float32)
    b = np.ones((1, 1, 4, 4), np.float32)
    assert compare(a, b, "x", 0.5).mask_agreement == 0.0


@pytest.mark.tflite
@pytest.mark.skipif(not HAS_TFLITE, reason="tflite extra not installed")
def test_cli_full_pipeline(tmp_path):
    code = main(["--out", str(tmp_path), "--runs", "2"])
    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text())
    backends = {r["backend"] for r in report["results"]}
    assert {"torch", "onnx", "tflite_fp32", "tflite_fp16"} <= backends
    assert (tmp_path / "preprocess_spec.json").exists()
