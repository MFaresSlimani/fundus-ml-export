"""Command line entry point: export, check parity, benchmark, write a report."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from PIL import Image

from . import __version__
from .benchmark import random_input, size_mb, time_fn
from .export import export_all
from .model import load_model
from .preprocess import preprocess
from .spec import DEFAULT_SPEC, PreprocessSpec
from .verify import compare, run_onnx, run_tflite, run_torch

# fp16 weights drift a little; a mask that disagrees on more than 0.5% of pixels is a real bug.
MIN_MASK_AGREEMENT = 0.995


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fundus-export", description=__doc__)
    p.add_argument("--out", type=Path, default=Path("build"))
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--arch", help="package.module:ClassName (default: TinyUNet reference)")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--image", type=Path, help="fundus image for the parity check (default: random input)")
    p.add_argument("--name", default="vessel_seg")
    p.add_argument("--no-tflite", action="store_true")
    p.add_argument("--runs", type=int, default=20)
    args = p.parse_args(argv)

    torch.manual_seed(0)
    spec = PreprocessSpec.load(args.spec)
    model = load_model(args.arch, args.checkpoint)
    result = export_all(model, spec, args.out, args.name, tflite=not args.no_tflite)
    shutil.copy(args.spec, args.out / "preprocess_spec.json")

    x = preprocess(Image.open(args.image), spec) if args.image else random_input(spec.height, spec.width, spec.channels)
    ref = run_torch(model, x)

    rows = []
    backends = [("onnx", result.onnx_path, run_onnx)]
    if result.tflite_fp32:
        backends += [("tflite_fp32", result.tflite_fp32, run_tflite), ("tflite_fp16", result.tflite_fp16, run_tflite)]
    rows.append({"backend": "torch", **time_fn(lambda: run_torch(model, x), runs=args.runs)})
    failed = False
    for name, path, runner in backends:
        y = runner(path, x)
        par = compare(ref, y, name, spec.threshold)
        ok = par.mask_agreement >= MIN_MASK_AGREEMENT
        failed |= not ok
        rows.append(
            {
                "backend": name,
                "file": path.name,
                "size_mb": round(size_mb(path), 3),
                "max_abs_diff": par.max_abs_diff,
                "mask_agreement": par.mask_agreement,
                "dice_vs_torch": par.dice_vs_torch,
                "parity_ok": ok,
                **time_fn(lambda p=path, r=runner: r(p, x), runs=args.runs),
            }
        )

    report = {"version": __version__, "input": "image" if args.image else "random", "results": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    (args.out / "report.md").write_text(_markdown(rows))
    print(_markdown(rows))
    return 1 if failed else 0


def _markdown(rows: list[dict]) -> str:
    head = "| backend | size MB | max abs diff | mask agreement | p50 ms | p90 ms | parity |\n|---|---|---|---|---|---|---|\n"
    lines = []
    for r in rows:
        lines.append(
            f"| {r['backend']} | {r.get('size_mb', '-')} | "
            f"{r.get('max_abs_diff', 0):.2e} | {r.get('mask_agreement', 1):.4f} | "
            f"{r['p50_ms']:.1f} | {r['p90_ms']:.1f} | {'ok' if r.get('parity_ok', True) else 'FAIL'} |"
        )
    return head + "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
