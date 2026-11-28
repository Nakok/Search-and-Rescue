"""Record a guided tour of the 3D viewer (docs/index.html) as the README's animated GIF.

Drives the real viewer in headless Chromium: serves docs/ on localhost, steps mission time and the camera through a fixed
script (staggered launch at the pads, out over the search area, back to the pads for the first landings and battery swaps,
the find, the rest of the mission), screenshots each step and writes docs/media/viewer_tour.gif.

Needs Playwright with Chromium (not a project dependency):

    pip install playwright pillow numpy && python -m playwright install chromium
    python -m viz.capture_viewer [--mission ep09_cppo_ideal] [--out docs/media/viewer_tour.gif]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from viz.gif import save_gif

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
KEYS = ["#2f80ed", "#f2994a", "#9b51e0", "#27ae60", "#d0006f", "#1b998b", "#e8743b", "#1f2933", "#56ccf2", "#d35400", "#f2c94c"]

Vec = Tuple[float, float, float]


def _lerp(a: Vec, b: Vec, u: float) -> Vec:
    u = 3 * u * u - 2 * u * u * u
    return tuple(x + (y - x) * u for x, y in zip(a, b))          # type: ignore[return-value]


def tour(m: dict) -> List[Tuple[float, Vec, Vec, int]]:
    """(mission time, camera position, camera target, frame ms) per frame; positions in simulation metres (x east, y north, z up)."""
    bx, by = m["base"]["lkp"]
    W = m["meta"]["world_m"]
    T = m["meta"]["steps"] - 1
    ev = m["events"]
    first_land = min((e["t"] for e in ev if e["kind"] == "landing"), default=800)
    relaunch = min((e["t"] for e in ev if e["kind"] == "launch" and e["t"] > first_land), default=first_land + 200)
    found = m["summary"]["found_s"] if m["summary"]["found"] else None

    def close(angle_deg: float) -> Tuple[Vec, Vec]:
        a = math.radians(angle_deg)
        return (bx + 150 * math.cos(a), by + 150 * math.sin(a), 62.0), (bx, by, 28.0)

    over_pos, over_tgt = (W * 0.5, -W * 0.40, 2800.0), (W * 0.5, W * 0.48, 0.0)
    out: List[Tuple[float, Vec, Vec, int]] = []
    for t in range(0, 101, 3):                                                   # staggered launch, orbiting the pads
        p, g = close(-100 + 0.4 * t)
        out.append((t, p, g, 110))
    p0, g0 = close(-60)
    for k, t in enumerate(range(100, 421, 16)):                                  # pull out over the search area
        u = k / 20
        out.append((t, _lerp(p0, over_pos, u), _lerp(g0, over_tgt, u), 90))
    for t in range(420, first_land - 110, 40):
        out.append((t, over_pos, over_tgt, 90))
    p1, g1 = close(-130)
    zin = list(range(first_land - 110, first_land - 10, 14))
    for k, t in enumerate(zin):                                                  # back to the pads for the first landings
        u = k / max(len(zin) - 1, 1)
        out.append((t, _lerp(over_pos, p1, u), _lerp(over_tgt, g1, u), 90))
    for t in range(first_land - 10, relaunch + 60, 6):                           # descent, landing, battery swap, relaunch
        p, g = close(-130 + 0.12 * (t - first_land))
        out.append((t, p, g, 110))
    p2, g2 = close(-130 + 0.12 * (relaunch + 60 - first_land))
    end_zoom = relaunch + 300
    zs = list(range(relaunch + 60, end_zoom, 15))
    if found is not None and found > end_zoom:
        fx, fy = m["incident"]["person"]
        f_pos, f_tgt = (fx + 120, fy - 900, 900.0), (fx, fy, 0.0)
    else:
        f_pos, f_tgt = over_pos, over_tgt
    for k, t in enumerate(zs):                                                   # out again, towards where the find will happen
        u = k / max(len(zs) - 1, 1)
        out.append((t, _lerp(p2, f_pos, u), _lerp(g2, f_tgt, u), 90))
    if found is not None and found > end_zoom:
        for t in range(end_zoom, int(found) + 120, 12):                          # the find
            out.append((t, f_pos, f_tgt, 100 if t < found else 160))
        start = int(found) + 120
        zs = list(range(start, start + 200, 16))
        for k, t in enumerate(zs):
            u = k / max(len(zs) - 1, 1)
            out.append((t, _lerp(f_pos, over_pos, u), _lerp(f_tgt, over_tgt, u), 90))
        start += 200
    else:
        start = end_zoom
    for t in range(start, T, 150):                                               # the rest of the mission
        out.append((t, over_pos, over_tgt, 90))
    out.append((T, over_pos, over_tgt, 3000))
    return out


def main(argv: List[str] | None = None) -> int:
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mission", default="ep09_cppo_ideal")
    p.add_argument("--out", default=str(DOCS / "media" / "viewer_tour.gif"))
    p.add_argument("--size", default="1280x720", help="browser viewport")
    p.add_argument("--scale", type=float, default=0.66, help="GIF size relative to the viewport")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args(argv)
    m = json.loads((DOCS / "missions" / f"{a.mission}.json").read_text())
    steps = tour(m)
    vw, vh = (int(v) for v in a.size.split("x"))
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(a.port), "--bind", "127.0.0.1", "-d", str(DOCS)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    frames: List[Image.Image] = []
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            page = b.new_page(viewport={"width": vw, "height": vh})
            page.goto(f"http://127.0.0.1:{a.port}/index.html?m={a.mission}&hud=min&play=0&cam=base&capture=1")
            page.wait_for_selector("#loading.hidden", state="attached", timeout=60000)
            page.evaluate("() => window.sarViewer.render()")
            page.wait_for_timeout(500)
            for k, (t, pos, tgt, _ms) in enumerate(steps):
                page.evaluate("([t, p, g]) => { const v = window.sarViewer; v.pause(); v.view(p, g); v.seek(t); v.render(); v.render(); }",
                              [t, list(pos), list(tgt)])
                img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                frames.append(img.resize((int(vw * a.scale), int(vh * a.scale)), Image.LANCZOS))
                if k % 25 == 0:
                    print(f"frame {k}/{len(steps)} t={t}", flush=True)
            b.close()
    finally:
        srv.terminate()
    save_gif(frames, Path(a.out), [s[3] for s in steps], colors=160, keys=KEYS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
