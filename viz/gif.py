"""Write an animated GIF with one shared palette (consistent colours across frames, no flicker)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from PIL import Image


def save_gif(frames: List[Image.Image], path: Path, ms: int | Sequence[int], colors: int = 160, keys: Sequence[str] = ()) -> None:
    """``keys``: colours that must survive quantisation exactly (drone colours, markers); they are added to the palette sample as swatches."""
    w, h = frames[0].size
    picks = frames[:: max(1, len(frames) // 6)] + [frames[-1]]
    rows = (len(keys) + 9) // 10
    sh = max(48, h // 3)                                    # swatch height: enough pixels that median cut keeps each key colour
    montage = Image.new("RGB", (w, h * len(picks) + sh * rows), "white")
    for k, f in enumerate(picks):
        montage.paste(f.convert("RGB"), (0, h * k))
    for k, c in enumerate(keys):
        montage.paste(Image.new("RGB", (w // 10, sh), c), ((k % 10) * (w // 10), h * len(picks) + sh * (k // 10)))
    pal = montage.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = [f.convert("RGB").quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0, optimize=True, disposal=1)
    print(f"wrote {path} ({Path(path).stat().st_size / 1e6:.1f} MB, {len(frames)} frames)", flush=True)
