"""Stream a landmark pullback with depth-dependent motion and layered type."""

import math
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

from pic2panning.backends.creative.relative import predict_relative
from pic2panning.schemas.creative.motion.reveal import (
    RevealRequest,
    RevealTitle,
)
from pic2panning.schemas.jobs import JobResult
from pic2panning.tools.frames import frame_count
from pic2panning.tools.io import (
    atomic_output,
    materialize,
    read_image,
    require_file,
)
from pic2panning.tools.media import StoryEncoding, encode_frames


def _ease(progress: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1, max(0, progress)))


class View(NamedTuple):
    """Source pixels per output pixel, origin, and near-plane travel."""

    scale: float
    left: float
    top: float
    drift: float


def viewport(job: RevealRequest, image: Image.Image, t: float) -> View:
    """Reserve lateral headroom and rotate around the far plane."""
    w, h = job.size.as_tuple
    pull = _ease(t / job.pullback_end)
    arc = _ease((t - job.arc_start) / (1 - job.arc_start))
    wide = min(
        image.height / h * 0.974, image.width / (w * (1 + abs(job.travel)))
    )
    scale = wide / job.zoom ** (1 - pull)
    drift = job.travel * w * wide * (arc - 0.426) * (0.23 + 0.77 * pull)
    x, y = (
        a + (b - a) * pull
        for a, b in zip(job.opening, job.center, strict=True)
    )
    left = min(
        image.width - w * scale - max(0, drift),
        max(-min(0, drift), x * image.width - w * scale / 2),
    )
    top = min(
        image.height - h * scale, max(0, y * image.height - h * scale / 2)
    )
    return View(scale, left, top, drift if job.parallax else 0)


type Box = tuple[int, int, int, int]
type Quad = tuple[float, float, float, float, float, float, float, float]
type Mesh = list[tuple[Box, Quad]]


def _mesh(
    job: RevealRequest, image: Image.Image, depth: Image.Image, view: View
) -> Mesh:
    w, h = job.size.as_tuple
    xs = np.unique(np.linspace(0, w, 49, dtype=int))
    ys = np.unique(np.linspace(0, h, 85, dtype=int))
    xx, yy = np.meshgrid(xs, ys)
    base = view.left + xx * view.scale
    y = view.top + yy * view.scale
    x = base
    values = np.asarray(depth, dtype=np.float32) / 255
    iy = np.clip(y / image.height * (depth.height - 1), 0, depth.height - 1)
    row = iy.astype(int)
    row2 = np.minimum(row + 1, depth.height - 1)
    for _ in range(4):
        ix = np.clip(x / image.width * (depth.width - 1), 0, depth.width - 1)
        col = ix.astype(int)
        col2 = np.minimum(col + 1, depth.width - 1)
        a = values[row, col] + (values[row, col2] - values[row, col]) * (
            ix - col
        )
        b = values[row2, col] + (values[row2, col2] - values[row2, col]) * (
            ix - col
        )
        x = base + view.drift * np.maximum(0, a + (b - a) * (iy - row) - 0.022)
    if np.any(np.diff(x, axis=1) <= 0):
        raise ValueError("Depth warp folds over itself. Reduce travel")
    points = np.stack(
        (x, np.clip(y - 0.095 * (x - base), 0, image.height)), axis=-1
    )
    quads = np.concatenate(
        (points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]),
        axis=-1,
    )
    boxes = np.stack(
        (xx[:-1, :-1], yy[:-1, :-1], xx[1:, 1:], yy[1:, 1:]), axis=-1
    )
    return [
        (tuple(box), tuple(quad))
        for box, quad in zip(
            boxes.reshape(-1, 4).tolist(),
            quads.reshape(-1, 8).tolist(),
            strict=True,
        )
    ]


def develop_photo(image: Image.Image, job: RevealRequest) -> Image.Image:
    """Shape luminance once, preserving hue and the available RGB headroom."""
    if not any((job.contrast, job.shadows, job.clarity, job.texture)):
        return image.copy()
    radius = max(image.size) / 4320
    with (
        image.convert("L") as gray,
        gray.filter(ImageFilter.GaussianBlur(26 * radius)) as broad,
        gray.filter(ImageFilter.GaussianBlur(9 * radius)) as local,
        gray.filter(ImageFilter.GaussianBlur(3 * radius)) as medium,
        gray.filter(ImageFilter.GaussianBlur(0.65 * radius)) as fine,
    ):
        result = image.copy()
        for top in range(0, image.height, 256):
            box = (0, top, image.width, min(top + 256, image.height))
            y, base, near, mid, sharp = (
                np.asarray(layer.crop(box), dtype=np.float32)
                for layer in (gray, broad, local, medium, fine)
            )
            tone = y / 255
            weight = np.sin(np.pi * tone)
            delta = job.contrast * (6 * weight + 0.085 * (y - near))
            delta += job.shadows * 4 * tone * (1 - tone) ** 4
            delta += job.clarity * 0.46 * weight * np.tanh((mid - base) / 48)
            delta += job.texture * 0.30 * weight * np.tanh((sharp - mid) / 24)
            rgb = np.asarray(image.crop(box), dtype=np.float32)
            offset = np.clip(delta, -rgb.min(axis=2), 255 - rgb.max(axis=2))
            with Image.fromarray(
                np.rint(rgb + offset[:, :, None]).astype(np.uint8)
            ) as strip:
                result.paste(strip, box)
        return result


def _aligned(path: str, image: Image.Image) -> Image.Image:
    with (
        TemporaryDirectory() as directory,
        Image.open(materialize(path, directory)) as original,
        ImageOps.exif_transpose(original) as source,
    ):
        if abs(source.width - source.height * image.width / image.height) > 2:
            raise ValueError("Map and oriented photo aspect ratios must match")
        if source.mode.startswith("I;16"):
            return Image.fromarray(
                (np.asarray(source) / 257).round().astype(np.uint8)
            )
        return source.convert("L")


def _occlusion(
    title: RevealTitle, image: Image.Image, depth: Image.Image
) -> Image.Image:
    if title.mask:
        with _aligned(title.mask, image) as mask:
            return mask.resize(image.size, Image.Resampling.BILINEAR)
    if title.contour:
        xs, ys = zip(*title.contour, strict=True)
        edge = np.interp(np.arange(image.width) / image.width, xs, ys)
        below = np.arange(image.height, dtype=np.float32)[
            :, None
        ] / image.height - edge.astype(np.float32)
        with image.convert("L") as gray:
            dark = np.clip(
                (158 - np.asarray(gray, dtype=np.float32)) / 57, 0, 1
            )
        alpha = np.clip((below - 0.0035) / 0.009, 0, 1) * dark
        return Image.fromarray((255 * alpha).astype(np.uint8))
    with depth.point(
        lambda v: min(255, max(0, (v - 255 * title.plane) * 10))
    ) as matte:
        return matte.resize(image.size, Image.Resampling.BILINEAR)


def _letters(title: RevealTitle, width: int) -> Image.Image:
    font = (
        ImageFont.truetype(
            require_file(title.font), size=180, index=title.font_index
        )
        if title.font
        else ImageFont.load_default(size=180)
    )
    length = sum(font.getlength(ch) + 34 for ch in title.text)
    with Image.new("L", (math.ceil(length) + 360, 540)) as canvas:
        draw = ImageDraw.Draw(canvas)
        x = 180.0
        for char in title.text:
            draw.text((x, 180), char, fill=255, font=font)
            x += font.getlength(char) + 34
        bounds = canvas.getbbox()
        if not bounds:
            raise ValueError("Title contains no visible glyphs")
        with canvas.crop(bounds) as crop:
            return crop.resize(
                (width, max(1, round(width * crop.height / crop.width))),
                Image.Resampling.LANCZOS,
            )


class Layers(NamedTuple):
    """Image buffers shared by every frame in this job."""

    photo: Image.Image
    depth: Image.Image
    letters: Image.Image | None
    matte: Image.Image | None


def _overlay(
    frame: Image.Image,
    layers: Layers,
    title: RevealTitle,
    view: View,
    t: float,
) -> None:
    letters = layers.letters
    if letters is None or layers.matte is None or t <= title.start:
        return
    u = min(1, (t - title.start) / (title.end - title.start))
    opacity = title.opacity * u * u * (3 - 2 * u)
    x = (
        view.left
        + view.drift * title.plane
        - title.x * layers.photo.width
        + letters.width / 2
    )
    y = (
        view.top
        - view.drift * title.plane * 0.095
        - title.y * layers.photo.height
        + letters.height / 2
    )
    transform = (view.scale, 0, x, 0, view.scale, y)
    with (
        letters.transform(
            frame.size,
            Image.Transform.AFFINE,
            transform,
            Image.Resampling.BICUBIC,
        ) as glyphs,
        ImageChops.invert(layers.matte) as clear,
        ImageChops.multiply(glyphs, clear) as visible,
        visible.point(lambda v: round(v * opacity)) as alpha,
    ):
        frame.paste((239, 246, 249), (0, 0, *frame.size), alpha)


def _sample(job: RevealRequest, layers: Layers, t: float) -> Image.Image:
    view = viewport(job, layers.photo, t)
    mesh = _mesh(job, layers.photo, layers.depth, view)
    frame = layers.photo.transform(
        job.size.as_tuple, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC
    )
    if job.title and layers.matte and t > job.title.start:
        with layers.matte.transform(
            frame.size, Image.Transform.MESH, mesh, Image.Resampling.BILINEAR
        ) as matte:
            _overlay(frame, layers._replace(matte=matte), job.title, view, t)
    return frame


def _frame(job: RevealRequest, layers: Layers, t: float) -> Image.Image:
    """Integrate a half-frame exposure along the actual camera trajectory."""
    if job.export != "instagram-story":
        return _sample(job, layers, t)
    intervals = frame_count(job.duration, job.fps) - 1
    total = np.zeros((job.size.height, job.size.width, 3), dtype=np.uint16)
    # Midpoints of five equal shutter slices. Ease to a closed shutter at
    # the endpoints so the first and last compositions remain exact.
    span = min(0.5 / intervals, 2 * t, 2 * (1 - t))
    for offset in (-0.4, -0.2, 0, 0.2, 0.4):
        with _sample(job, layers, t + offset * span) as sample:
            total += np.asarray(sample)
    return Image.fromarray(((total + 2) // 5).astype(np.uint8))


def _prepare(job: RevealRequest, stack: ExitStack) -> Layers:
    source = stack.enter_context(read_image(job.source))
    source.thumbnail((4320, 4320), Image.Resampling.LANCZOS)
    photo = stack.enter_context(develop_photo(source, job))
    if job.export == "instagram-story":
        # Filter once in source space so thin lines retain consistent weight
        # as they pass between output pixels.
        radius = 0.52 * viewport(job, photo, 1).scale
        photo = stack.enter_context(
            photo.filter(ImageFilter.GaussianBlur(radius))
        )
    raw = stack.enter_context(
        _aligned(job.depth_map, photo)
        if job.depth_map
        else predict_relative(photo, require_file(job.onnx or ""))
    )
    raw.thumbnail((882, 882))
    with raw.filter(ImageFilter.MedianFilter(5)) as clean:
        depth = stack.enter_context(
            clean.filter(ImageFilter.GaussianBlur(max(raw.size) * 0.022))
        )
    if not job.title:
        return Layers(photo, depth, None, None)
    letters = stack.enter_context(
        _letters(job.title, max(1, round(photo.width * job.title.width)))
    )
    matte = stack.enter_context(_occlusion(job.title, photo, raw))
    return Layers(photo, depth, letters, matte)


def render_reveal(job: RevealRequest) -> JobResult:
    """Use identical camera and typography math for previews and movies."""
    inputs = [job.source, job.onnx, job.depth_map]
    if job.title:
        inputs.extend((job.title.mask, job.title.font))
    paths = [item for item in inputs if item]
    count = frame_count(job.duration, job.fps)
    with (
        atomic_output(job.output, paths, overwrite=job.overwrite) as target,
        ExitStack() as stack,
    ):
        layers = _prepare(job, stack)
        if job.preview is not None:
            with _frame(job, layers, job.preview) as frame:
                frame.save(target)
            count = 1
        else:
            frames = (
                _frame(job, layers, i / (count - 1)) for i in range(count)
            )
            quality = job.encoding
            if job.export == "instagram-story":
                quality = StoryEncoding(crf=quality.crf, preset=quality.preset)
            count = encode_frames(
                frames,
                target,
                job.size,
                job.fps,
                quality,
            )
    return JobResult(
        outputs=(job.output,),
        width=job.size.width,
        height=job.size.height,
        frames=count,
        duration=None if job.preview is not None else count / job.fps,
    )
