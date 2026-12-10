import json

import numpy as np
import pytest
from PIL import Image

from fundus_export.preprocess import letterbox, preprocess, to_nchw, to_nhwc
from fundus_export.spec import DEFAULT_SPEC, PreprocessSpec


@pytest.fixture
def spec():
    return PreprocessSpec.load(DEFAULT_SPEC)


def test_output_shape_and_dtype(spec):
    x = preprocess(Image.new("RGB", (1000, 700), (128, 64, 32)), spec)
    assert x.shape == (1, spec.height, spec.width, 3)
    assert x.dtype == np.float32


def test_letterbox_keeps_aspect_and_centers(spec):
    boxed, (left, top, w, h) = letterbox(Image.new("RGB", (1024, 512)), spec)
    assert boxed.size == (spec.width, spec.height)
    assert (w, h) == (512, 256)
    assert (left, top) == (0, 128)


def test_normalization_matches_formula(spec):
    color = (200, 100, 50)
    x = preprocess(Image.new("RGB", (spec.width, spec.height), color), spec)
    expected = (np.array(color) / spec.scale - np.array(spec.mean)) / np.array(spec.std)
    np.testing.assert_allclose(x[0, 10, 10], expected, rtol=1e-5)


def test_padding_uses_pad_value(spec):
    x = preprocess(Image.new("RGB", (1024, 512), (255, 255, 255)), spec)
    pad = (np.full(3, spec.pad_value) / spec.scale - np.array(spec.mean)) / np.array(spec.std)
    np.testing.assert_allclose(x[0, 0, 0], pad, rtol=1e-5)


def test_layout_roundtrip():
    x = np.random.default_rng(1).standard_normal((1, 8, 6, 3)).astype(np.float32)
    np.testing.assert_array_equal(to_nhwc(to_nchw(x)), x)


def test_spec_rejects_bad_std(tmp_path):
    raw = json.loads(DEFAULT_SPEC.read_text())
    raw["normalize"]["std"] = [0.2, 0.0, 0.2]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        PreprocessSpec.load(bad)
