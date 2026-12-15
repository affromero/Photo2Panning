"""A two-stage photo move and a title placed inside the scene."""

from typing import Annotated, Literal, Self

from klogr.path import get_suffix
from pydantic import Field, model_validator

from pic2panning.schemas.base import (
    NonEmptyString,
    PositiveFloat,
    PydanticBaseModel,
    Size,
)
from pic2panning.schemas.media import Encoding, EncodingPreset

type Fraction = Annotated[float, Field(ge=0, le=1)]


class RevealTitle(PydanticBaseModel):
    """A source-anchored title. Times are fractions of the whole shot."""

    text: NonEmptyString = Field(max_length=128, pattern=r"^[^\r\n]+$")
    font: NonEmptyString | None = None
    font_index: Annotated[int, Field(ge=0)] = 0
    x: Fraction = 0.689
    y: Fraction = 0.20
    width: Annotated[float, Field(gt=0, le=1)] = 0.273
    plane: Fraction = 0.085
    opacity: Fraction = 0.50
    start: Fraction = 0.15
    end: Fraction = 0.44
    mask: NonEmptyString | None = None
    """Optional aligned white foreground matte replacing inferred occlusion."""
    contour: tuple[tuple[Fraction, Fraction], ...] = ()
    """Source-space upper edge of dark silhouettes, ordered left to right."""

    @model_validator(mode="after")
    def check_title(self) -> Self:
        """Require a usable fade and a single method of masking."""
        if self.start >= self.end:
            raise ValueError("Title fade must finish after it starts")
        if self.font_index and not self.font:
            raise ValueError("A font index requires a font file")
        if self.contour and (
            self.mask
            or len(self.contour) < 2
            or any(
                a[0] >= b[0]
                for a, b in zip(self.contour, self.contour[1:], strict=False)
            )
        ):
            raise ValueError(
                "Use a mask or a contour with increasing x coordinates"
            )
        return self


type Slider = Annotated[float, Field(ge=-100, le=100)]


def _default_fps(data: dict[str, object]) -> int:
    return 30 if data.get("export") == "instagram-story" else 60


class RevealRequest(PydanticBaseModel):
    """Pull back from a landmark, then travel laterally by relative depth."""

    kind: Literal["reveal"] = "reveal"
    source: NonEmptyString
    output: NonEmptyString
    depth_map: NonEmptyString | None = None
    """Aligned grayscale image with near objects in white."""
    onnx: NonEmptyString | None = None
    """Local Depth Anything V2 Small ONNX file."""
    title: RevealTitle | None = None
    size: Size = Size(width=1080, height=1920)
    duration: PositiveFloat = 10
    export: Literal["standard", "instagram-story"] = "standard"
    """Story delivery uses 1080 by 1920 at 30 fps and limited-rate H.264."""
    fps: Annotated[int, Field(ge=1, le=120, strict=True)] = Field(
        default_factory=_default_fps
    )
    encoding: Encoding = Encoding(crf=16, preset=EncodingPreset.FAST)
    opening: tuple[Fraction, Fraction] = (0.6574, 0.203)
    """Opening center in the oriented source."""
    center: tuple[Fraction, Fraction] = (0.6875, 0.4865)
    """Center after the pullback."""
    zoom: Annotated[float, Field(ge=1, le=16)] = 2.49
    pullback_end: Annotated[float, Field(gt=0, le=1)] = 0.44
    arc_start: Annotated[float, Field(ge=0, lt=1)] = 0.30
    travel: Annotated[float, Field(ge=-1, le=1)] = 0.60
    """Signed near-plane displacement in final viewport widths."""
    parallax: bool = True
    """Disable only depth displacement to compare the same framing."""
    contrast: Fraction = 1
    """Amount of the gentle luminance-only adjustment."""
    shadows: Slider = 0
    """Lift or deepen low tones with a protected black point."""
    clarity: Slider = 0
    """Broad midtone contrast with a bounded edge response."""
    texture: Slider = 0
    """Fine detail between two blur radii, excluding pixel noise."""
    preview: Fraction | None = None
    """Write one PNG frame at this fraction instead of encoding a movie."""
    overwrite: bool = False

    @model_validator(mode="after")
    def check_render(self) -> Self:
        """Validate the input contract before opening files or native code."""
        if bool(self.onnx) == bool(self.depth_map):
            raise ValueError("Supply exactly one of depth_map or onnx")
        suffix = ".png" if self.preview is not None else ".mp4"
        if get_suffix(self.output).lower() != suffix:
            raise ValueError(f"Expected {suffix} output")
        if self.export == "instagram-story" and (
            self.fps != 30 or self.size.as_tuple != (1080, 1920)
        ):
            raise ValueError("instagram-story requires 1080 by 1920 at 30 fps")
        if self.size.width % 2 or self.size.height % 2:
            raise ValueError("Reveal dimensions must be even")
        if self.fps * self.duration <= 1:
            raise ValueError("A reveal needs at least two frames")
        return self
