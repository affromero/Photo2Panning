# A landmark reveal from one photo

Use the [sample job](../examples/reveal.json) from the repository root.
It uses a bundled photograph and a matching depth preview. FFmpeg must be
on PATH. The example writes a 540 × 960 draft. Omit its size and fps fields
for a 1080 × 1920, 60 fps Story. The ten-second export is silent.

```bash
uv run pic2panning run examples/reveal.json
```

The [city recipe](../examples/reveal-city.json) preserves the full-size
camera path, translucent title, branch contour and tonal settings. Supply
your own photo and model paths before running it. The included contour
matches one specific skyline. Remove it for automatic depth occlusion,
or trace the branches in the new photo. Change the text and font as needed.

```bash
uv run --extra reveal pic2panning run examples/reveal-city.json
```

## Choose the starting frame

Use the original photo. A 6000 × 4000 landscape gives a 2250 × 4000
portrait crop before zooming. A 1024 × 682 copy only gives about 384
pixels across that crop. Check the opening frame for softness first.

Positions are fractions of the oriented photo, measured from the upper
left. Times are fractions of the shot. The camera starts on `opening` at
`zoom` magnification and finishes at `center`. The renderer reserves room
at the edges to keep the photo covering the frame.

Set `preview` to a number from 0 to 1 and change `output` to a PNG path
for a single frame. This uses the same renderer as the MP4. For example,
save the first frame, the middle of the fade and the end of the arc.

```python
from pathlib import Path
from pic2panning import RevealRequest, render_reveal

recipe = Path("examples/reveal.json").read_text()
for position in (0, 0.295, 1):
    job = RevealRequest.model_validate_json(recipe)
    settings = job.model_dump()
    settings.update(preview=position, output=f"check-{position}.png")
    render_reveal(RevealRequest.model_validate(settings))
```

## Make depth visible

Choose exactly one depth input.

* `depth_map` accepts a registered grayscale map with light foreground
  and dark distance. An 8-bit PNG or the 16-bit preview from the
  [depth operation](depth.md) works. Check alignment and aspect ratio.
  A raw metric TIFF has different units and polarity.
* `onnx` takes a local, trusted, dynamic
  [Depth Anything V2 Small export](https://huggingface.co/onnx-community/depth-anything-v2-small)
  with the `pixel_values` input. Replace the depth_map field and run
  `uv run --extra reveal pic2panning run my-job.json`. The optional runtime
  estimates near-white relative depth on CPU once per job. It does not
  download weights.

With the defaults, the sideways move begins at 3 seconds and the zoom
ends at 4.4 seconds. Watch the nearest trees against a distant landmark
during the remaining 5.6 seconds. Set `parallax` to false in a second job
with a different output to isolate the effect without changing the crop.
Positive `travel` reveals the right side. Negative values reverse direction.
Start near 0.1 for abrupt depth edges and increase for gradual landscapes.
This is a warped photograph. It cannot recover hidden surfaces. Reduce
travel if rigid objects bend or the renderer detects a fold.

## Put the letters inside the scene

Omit `title` for a clean plate. For a title, set `text`, center `x` and
`y`, and `width` as a fraction of photo width. Use `font` and `font_index`
to choose a local typeface. The title follows its own `plane` from 0
(far) to 1 (near). Closer objects cover it. Adjust the plane until the
word is legible and a few foreground edges overlap the letters.

The default fade starts at 1.5 seconds and eases to 50% opacity at
4.4 seconds. For an exact silhouette, supply a source-aligned `title.mask`
where white hides text. For dark branches against snow, an alternative is
`"contour": [[0.2, 0.24], [0.5, 0.18], [0.8, 0.26]]`. Trace the top edge
left to right. Dark pixels below this line occlude the letters. Either
override travels with the photo while the title moves independently.

## Tune the original colors

The example uses `shadows: 32`, `clarity: 16` and `texture: 21`. Each
slider accepts -100 to 100. These are local controls with their own
response curves. Shadows target low tones, clarity adjusts broad midtone
contrast and texture shapes fine detail. The same offset is applied to
all RGB channels with headroom protection. Inspect branches at full size
and lower texture if they shimmer. Set all three and `contrast` to zero
to compare the untouched colors.

Save each selected variation as JSON. A [project](projects.md) can also
use a reveal operation as a node. Keep personal photographs, masks,
local paths and weights outside shared examples.

## Export an Instagram Story

Set `"export": "instagram-story"` in a reveal job. Remove any existing
`size` and `fps` overrides or explicitly set 1080 × 1920 and 30 fps.
The renderer filters the source photo once before resampling. Each
30 fps frame integrates five camera positions over a half-frame exposure
(about 1/60 second). The title, matte and scene travel together through
the exposure. This reduces shimmer on moving branches and railings.
The PNG preview uses the same exposure. Rendering costs more than the
standard single-sample export. The MP4 uses H.264 with limited-range BT.709,
4:2:0 chroma, a 12 Mb/s rate limit with a 24 Mb buffer and a ten-second
maximum keyframe interval. Instagram may compress the file again.

When reviewing a zoom, step through fine details at full resolution. Look
for pulsing on tree branches or roof lines, especially at regular intervals.
To compare a pulse with keyframe timing, list the full frames in the export.

```bash
ffprobe -v error -select_streams v:0 -skip_frame nokey -show_frames \
  -show_entries frame=pts_time -of csv=p=0 city-story.mp4
```

For the city recipe, this command retains the existing motion and fade
while reducing texture from 21 to 13. It requires jq and the local input
files described above. Use a fresh output path for each variant.

```bash
jq '.export="instagram-story" | .fps=30 | .texture=13 |
    .encoding.preset="medium" | .output="city-story.mp4"' \
    examples/reveal-city.json > city-story.json
uv run --extra reveal pic2panning run city-story.json
```
