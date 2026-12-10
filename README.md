# fundus-ml-export

Export retinal vessel segmentation models from PyTorch to ONNX and TFLite so they can run on a phone, and prove the exported files give the same answer as the original model.

This is the model side of a Flutter app that segments retinal vessels on-device. It comes out of my PhD work on deep learning for retinal vessel segmentation (LIMOSE Laboratory, Université M'Hamed Bougara de Boumerdès).

## What it does

```
PyTorch model ──► ONNX ──► TFLite fp32
                    │  └──► TFLite fp16 (half the size)
                    └──► parity check + benchmark ──► report.md / report.json
```

One command exports every format, runs the same input through each backend, compares the masks against PyTorch, measures latency and fails if any backend drifts.

## Quick start

```bash
pip install -e ".[tflite,dev]"   # TFLite export needs Python 3.12+
fundus-export --out build
```

Output in `build/`:

| file | what it is |
|---|---|
| `vessel_seg.onnx` | ONNX, NCHW input |
| `vessel_seg_float32.tflite` | TFLite, NHWC input |
| `vessel_seg_float16.tflite` | TFLite with fp16 weights, runs on any CPU |
| `preprocess_spec.json` | preprocessing contract, bundle it with the app |
| `report.md`, `report.json` | parity and latency per backend |

### Your own model

```bash
fundus-export --arch my_models.unet:AttentionUNet --checkpoint weights.pt --image sample_fundus.png
```

`--arch` takes `package.module:ClassName`. The checkpoint can be a raw `state_dict` or `{"state_dict": ...}`. The model must return probabilities (sigmoid inside `forward`), so the app gets the same numbers the model was validated on.

Without `--arch`, a small reference U-Net (`TinyUNet`) is used. It keeps the pipeline testable in CI without real weights.

## Reference run

`TinyUNet`, random input, 512x512, CPU (2 cores), 5 runs:

| backend | size MB | max abs diff vs torch | mask agreement | p50 ms |
|---|---|---|---|---|
| torch | - | 0 | 1.0000 | 45.5 |
| onnx | 0.124 | 6.0e-08 | 1.0000 | 37.7 |
| tflite_fp32 | 0.124 | 6.0e-08 | 1.0000 | 111.6 |
| tflite_fp16 | 0.068 | 9.5e-06 | 1.0000 | 108.7 |

Desktop CPU latency says little about a phone. The numbers that matter here are the parity columns: every backend produces the same mask.

## Design decisions

**One preprocessing spec for Python and Dart.** The most common on-device ML bug is the app preprocessing images slightly differently from training (another resize, channel order or normalization). `spec/preprocess_spec.json` is the single source of truth. Python reads it here and the Flutter app reads the same file, so a change in one place cannot silently break the other. `src/fundus_export/preprocess.py` is the reference implementation the Dart code is tested against.

**Letterbox, not stretch.** Fundus images come in many aspect ratios. Stretching distorts vessel width, which is the thing being measured, so images are resized keeping their aspect ratio and padded.

**Parity is measured on the mask, not only raw values.** Small floating point drift is normal, especially in fp16. What matters clinically is whether a pixel is called vessel or not, so the check fails when masks disagree on more than 0.5% of pixels.

**TorchScript ONNX exporter, on purpose.** The newer `torch.export` based exporter is the default in recent PyTorch, but onnx2tf's TensorFlow converter path misreads its weight layout. The legacy exporter is used until that is fixed.

**fp16 that runs everywhere.** onnx2tf's default backend writes fp16 models with float16 activations, which CPU kernels and older phones reject. Forcing the TensorFlow converter backend gives float16 weights that are dequantized at load: half the download size, works on every device.

## Tests

```bash
pytest -q                 # everything (about 10 s)
pytest -q -m "not tflite" # skip the slow TFLite conversion
```

Covers preprocessing math, letterboxing, spec validation, checkpoint loading, ONNX parity and the full CLI pipeline.

## Roadmap

- [ ] int8 quantization with a calibration set from CHASE_DB1 / DRIVE
- [ ] Dart golden tests: same input through `preprocess.py` and the Flutter preprocessing, byte comparison
- [ ] Core ML export for iOS
- [ ] On-device benchmarks (Pixel, Galaxy, iPhone)

## License

MIT
