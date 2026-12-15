"""Optional CPU inference for the dynamic Depth Anything V2 Small export."""

from importlib import import_module
from typing import Protocol, cast

import numpy as np
from PIL import Image

from pic2panning.errors import DependencyError, MediaError


class Session(Protocol):
    """Minimal inference API for the pixel_values export."""

    def run(self, names: None, feeds: dict[str, object], /) -> list[object]:
        """Evaluate one RGB batch."""
        ...


class Factory(Protocol):
    """Only the local inference entry point is needed."""

    def __call__(self, path: str, *, providers: list[str]) -> Session:
        """Load an explicitly selected local model."""
        ...


def predict_relative(image: Image.Image, model: str) -> Image.Image:
    """Return near-white disparity, aligned to the input photo."""
    try:
        factory = cast(
            "Factory", import_module("onnxruntime").InferenceSession
        )
    except ImportError as error:
        raise DependencyError(
            "Install the reveal extra for ONNX inference"
        ) from error
    scale = 882 / max(image.size)
    size = tuple(max(1, round(edge * scale / 14)) * 14 for edge in image.size)
    with image.resize((size[0], size[1]), Image.Resampling.LANCZOS) as rgb:
        pixels = np.asarray(rgb, dtype=np.float32) / 255
    batch = (
        (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    ).transpose(2, 0, 1)
    try:
        session = factory(model, providers=["CPUExecutionProvider"])
        outputs = session.run(
            None, {"pixel_values": batch[None].astype(np.float32)}
        )
    except Exception as error:
        raise MediaError(
            f"Depth Anything inference failed: {error}"
        ) from error
    depth = np.asarray(outputs[0], dtype=np.float32).squeeze()
    if depth.ndim != 2 or not np.isfinite(depth).all() or np.ptp(depth) <= 0:
        raise MediaError("Expected finite, nonconstant relative depth")
    values = (depth - depth.min()) / np.ptp(depth)
    return Image.fromarray(np.rint(values * 255).astype(np.uint8))
