"""Exercise source-relative movement, mattes, grading and job publication."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from pic2panning import (
    JOB_ADAPTER,
    JobResult,
    RevealRequest,
    RevealTitle,
    Size,
    render_reveal,
    run_job,
)
from pic2panning.tools.creative.reveal import develop_photo
from pic2panning.tools.projects.registry import file_inputs, resolve


@pytest.fixture
def shot(tmp_path: Path) -> RevealRequest:
    """Use two planes with the same horizontal ramp to measure motion."""
    pixels = np.tile(np.arange(240, dtype=np.uint8), (160, 1))
    with Image.fromarray(pixels) as photo:
        photo.save(tmp_path / "photo.png")
    depth = np.zeros_like(pixels, dtype=np.uint16)
    depth[80:] = 65535
    with Image.fromarray(depth) as disparity:
        disparity.save(tmp_path / "depth.png")
    return RevealRequest(
        source=str(tmp_path / "photo.png"),
        depth_map=str(tmp_path / "depth.png"),
        size=Size(width=90, height=160),
        output=str(tmp_path / "frame.png"),
        preview=1,
        overwrite=True,
        zoom=1,
        opening=(0.5, 0.5),
        center=(0.5, 0.5),
        contrast=0,
    )


def sample(job: RevealRequest, x: int, y: int) -> int:
    """Measure output luminance through the public JSON dispatch path."""
    result = run_job(JOB_ADAPTER.validate_json(job.model_dump_json()))
    with Image.open(job.output) as photo:
        assert photo.size == job.size.as_tuple
        assert isinstance(result, JobResult)
        assert result.outputs == (job.output,)
        return int(np.asarray(photo)[y, x, 0])


def test_planes(shot: RevealRequest) -> None:
    """The distant landmark stays locked while the near plane moves."""
    flat = shot.model_copy(update={"parallax": False})
    assert sample(shot, 45, 20) == sample(flat, 45, 20)
    assert sample(shot, 45, 140) > sample(flat, 45, 140) + 20
    left = shot.model_copy(update={"travel": -0.6})
    assert sample(left, 45, 140) < sample(flat, 45, 140) - 20


def test_transparent_title(shot: RevealRequest, tmp_path: Path) -> None:
    """Check gradual opacity and exact foreground cutout in output pixels."""
    title = RevealTitle(text="H", x=0.5, y=0.5, width=0.18, plane=1)
    fixed = shot.model_copy(update={"title": title, "parallax": False})
    early, half, late = (
        sample(fixed.model_copy(update={"preview": t}), 45, 80)
        for t in (0.15, 0.295, 0.44)
    )
    assert early < half < late < 240
    assert abs(2 * half - early - late) <= 2
    mask = tmp_path / "mask.png"
    with Image.new("L", (240, 160), 255) as matte:
        matte.save(mask)
    blocked = fixed.model_copy(
        update={"title": title.model_copy(update={"mask": str(mask)})}
    )
    assert sample(blocked, 45, 80) == early


def test_shadow_headroom(shot: RevealRequest) -> None:
    """Neutral adjustments lift shadows and preserve RGB differences."""
    with Image.new("RGB", (90, 90), (35, 50, 70)) as source:
        source.putpixel((0, 0), (255, 255, 255))
        settings = shot.model_copy(
            update={"shadows": 32, "clarity": 16, "texture": 21}
        )
        with develop_photo(source, settings) as photo:
            pixels = np.asarray(photo, dtype=int)
            assert pixels[50, 50, 0] > 35
            assert tuple(np.diff(pixels[50, 50])) == (15, 20)
            assert tuple(pixels[0, 0]) == (255, 255, 255)


def test_rejections(shot: RevealRequest) -> None:
    """Reject invalid fades, conflicting inputs and aliases before writes."""
    with pytest.raises(ValidationError, match="fade"):
        RevealTitle(text="A", start=0.5, end=0.4)
    with pytest.raises(ValidationError, match="exactly"):
        RevealRequest.model_validate(
            {**shot.model_dump(), "onnx": "model.onnx"}
        )
    with pytest.raises(ValueError, match="aliases"):
        render_reveal(shot.model_copy(update={"output": shot.source}))
    with Image.new("L", (20, 80)) as wrong:
        wrong.save(shot.depth_map or "")
    with pytest.raises(ValueError, match="aspect"):
        render_reveal(shot)
    assert not Path(shot.output).exists()


def test_project_files(tmp_path: Path) -> None:
    """Include all dependencies when resolving a saved operation."""
    job = RevealRequest(
        source="in.jpg",
        onnx="model.onnx",
        title=RevealTitle(text="A", mask="mask.png", font="font.ttf"),
        output="out.mp4",
    )
    assert set(file_inputs(resolve(job, str(tmp_path)))) == {
        str(tmp_path / name)
        for name in ("in.jpg", "model.onnx", "mask.png", "font.ttf")
    }


def test_movie(shot: RevealRequest, tmp_path: Path) -> None:
    """Stream a small movie with explicit timing."""
    movie = tmp_path / "test.mp4"
    result = render_reveal(
        shot.model_copy(
            update={
                "output": str(movie),
                "preview": None,
                "fps": 10,
                "duration": 0.4,
            }
        )
    )
    assert result.frames == 4
    assert result.duration == 0.4
    assert b"ftyp" in movie.read_bytes()[:16]


def test_contour_moves_with_foreground(shot: RevealRequest) -> None:
    """A dark silhouette covers a title until lateral motion reveals it."""
    title = RevealTitle(
        text="H",
        x=0.5,
        y=0.8,
        width=0.18,
        plane=0,
        start=0,
        end=0.1,
        contour=((0, 0.2), (0.5, 0.2), (0.52, 0.95), (1, 0.95)),
    )
    job = shot.model_copy(update={"title": title})
    before = job.model_copy(update={"preview": 0.3})
    baseline = sample(shot.model_copy(update={"preview": 0.3}), 45, 128)
    assert sample(before, 45, 128) == pytest.approx(baseline, abs=2)
    assert sample(job, 45, 128) > sample(shot, 45, 128) + 20


def test_example_jobs() -> None:
    """Keep both recipes executable under the public schema."""
    root = Path(__file__).resolve().parents[2]
    for name in ("reveal", "reveal-city"):
        job = JOB_ADAPTER.validate_json(
            (root / "examples" / f"{name}.json").read_text()
        )
        assert isinstance(job, RevealRequest)
        assert job.title
        assert job.title.start < job.pullback_end


def test_story_profile(shot: RevealRequest, tmp_path: Path) -> None:
    """The Story preset supplies 30 fps and rejects conflicting overrides."""
    settings = shot.model_dump(exclude={"fps", "size"})
    settings.update(
        export="instagram-story",
        preview=None,
        duration=0.1,
        output=str(tmp_path / "story.mp4"),
    )
    job = RevealRequest.model_validate(settings)
    assert job.fps == 30
    assert job.size.as_tuple == (1080, 1920)
    for conflict in ({"fps": 60}, {"size": shot.size}):
        with pytest.raises(ValidationError, match="instagram-story"):
            RevealRequest.model_validate({**settings, **conflict})
    result = render_reveal(job)
    assert result.frames == 3
    assert result.duration == 0.1
    assert (
        RevealRequest.model_validate({**settings, "export": "standard"}).fps
        == 60
    )


def test_moving_edge_softens_during_exposure(tmp_path: Path) -> None:
    """A moving edge spans more pixels than the same edge held still."""
    photo = tmp_path / "edge.png"
    depth = tmp_path / "depth.png"
    with Image.new("L", (2160, 1920)) as source:
        source.save(depth)
        source.paste(255, (1080, 0, 2160, 1920))
        source.save(photo)
    settings = RevealRequest(
        source=str(photo),
        depth_map=str(depth),
        output=str(tmp_path / "frame.png"),
        export="instagram-story",
        preview=0.5,
        overwrite=True,
        zoom=1,
        contrast=0,
        parallax=False,
        pullback_end=1,
        duration=1,
        opening=(0.5, 0.5),
        center=(0.5, 0.5),
    )
    widths = []
    for travel in (0, 0.2):
        job = settings.model_copy(
            update={
                "opening": (0.5 - travel, 0.5),
                "center": (0.5 + travel, 0.5),
            }
        )
        render_reveal(job)
        with Image.open(job.output) as image:
            line = np.asarray(image)[960, :, 0]
            widths.append(np.count_nonzero((line > 10) & (line < 245)))
            assert line[0] == 0
            assert line[-1] == 255
    assert widths[0] <= 4
    assert widths[1] > widths[0] + 10
