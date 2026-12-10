"""Load and validate the shared preprocessing spec."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SPEC = Path(__file__).resolve().parents[2] / "spec" / "preprocess_spec.json"


@dataclass(frozen=True)
class PreprocessSpec:
    height: int
    width: int
    channels: int
    keep_aspect: bool
    pad_value: int
    scale: float
    mean: tuple[float, ...]
    std: tuple[float, ...]
    threshold: float

    @classmethod
    def load(cls, path: str | Path = DEFAULT_SPEC) -> PreprocessSpec:
        raw = json.loads(Path(path).read_text())
        inp, norm, out = raw["input"], raw["normalize"], raw["output"]
        if inp["channel_order"] != "RGB":
            raise ValueError("Only RGB channel order is supported")
        if not (len(norm["mean"]) == len(norm["std"]) == inp["channels"]):
            raise ValueError("mean/std length must equal channel count")
        if any(s <= 0 for s in norm["std"]):
            raise ValueError("std values must be positive")
        return cls(
            height=inp["height"],
            width=inp["width"],
            channels=inp["channels"],
            keep_aspect=inp["keep_aspect"],
            pad_value=inp["pad_value"],
            scale=norm["scale"],
            mean=tuple(norm["mean"]),
            std=tuple(norm["std"]),
            threshold=out["threshold"],
        )
