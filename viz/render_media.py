"""Render the README's figures and animations from recorded missions (viz.record_mission) and training logs.

    python -m viz.render_media all                 # everything below into docs/media/
    python -m viz.render_media environment         # the radio world, the search area, the probability map, a block's sweep
    python -m viz.render_media timeline            # one mission's flight phases and batteries per drone
    python -m viz.render_media compare             # top-down CPPO vs lawnmower on the same incidents (GIF)
    python -m viz.render_media training            # learning curves from logs/v7 (needs the training logs)

The 3D animation at the top of the README is recorded from the interactive viewer itself: python -m viz.capture_viewer.
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from viz.gif import save_gif  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MISSIONS = REPO / "docs" / "missions"
MEDIA = REPO / "docs" / "media"

DRONE_COLORS = ["#2f80ed", "#f2994a", "#9b51e0", "#27ae60", "#eb5757", "#56ccf2"]
PHASE_COLORS = {
    "wait": "#c9ced6", "takeoff": "#56ccf2", "transit": "#2f80ed", "sweep": "#27ae60", "search": "#27ae60", "hold": "#f2c94c",
    "rth": "#f2994a", "landing": "#d35400", "queued": "#8d99ae", "swap": "#9b51e0", "parked": "#4f4f4f", "crashed": "#eb5757",
}
PHASE_LABELS = {
    "wait": "on pad, waiting to launch", "takeoff": "take-off and climb", "transit": "flying to its block", "sweep": "sweeping its block",
    "search": "sweeping its band", "hold": "held by separation guard", "rth": "return-to-launch", "landing": "descent and landing",
    "queued": "waiting for swap station", "swap": "battery swap", "parked": "parked", "crashed": "crashed",
}
INK = "#1f2933"
MUTED = "#6b7785"
PERSON = "#d0006f"
GRID = "#d8dde3"
PRIOR_CMAP = LinearSegmentedColormap.from_list("prior", ["#ffffff", "#fde9d9", "#f8b98a", "#e8743b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11})


# ---------------------------------------------------------------------------------------------------- data helpers
def load(name: str) -> Dict[str, Any]:
    return json.loads((MISSIONS / f"{name}.json").read_text())


def first_imaged(d: Dict[str, Any]) -> np.ndarray:
    c = d["coverage"]
    n = int(c["n"])
    return np.frombuffer(base64.b64decode(c["first_imaged_u16_b64"]), dtype="<u2").reshape(n, n)   # [ix, iy]


def prior_map(d: Dict[str, Any], n: int = 300) -> np.ndarray:
    """The planner's probability map (Gaussian around the incident's prior centre), [iy, ix] for imshow."""
    w = d["meta"]["world_m"]
    xs = (np.arange(n) + 0.5) * w / n
    mx, my = d["incident"]["prior_mean"]
    s = d["incident"]["prior_sigma_m"]
    gx = np.exp(-0.5 * ((xs - mx) / s) ** 2)
    gy = np.exp(-0.5 * ((xs - my) / s) ** 2)
    m = np.outer(gy, gx)
    return m / m.max()


def mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def phases(d: Dict[str, Any]) -> List[str]:
    return d["meta"]["phases"]


def fig_image(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def segments(seq: Sequence[int]) -> List[Tuple[int, int, int]]:
    out, start = [], 0
    for t in range(1, len(seq) + 1):
        if t == len(seq) or seq[t] != seq[start]:
            out.append((start, t, seq[start]))
            start = t
    return out


# ---------------------------------------------------------------------------------------------------- environment
def environment(name: str = "ep09_cppo_ideal") -> None:
    d = load(name)
    w = d["meta"]["world_m"]
    rw = d["meta"]["radio_world_m"]
    ox, oy = d["radio"]["offset"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.08]})

    # left: the 5 km ns-3 radio world, its 12 LTE sites, and where this mission's search area lies in it
    a.add_patch(Rectangle((0, 0), rw / 1000, rw / 1000, fc="#f4f6f8", ec=GRID, lw=1.2))
    for s in d["radio"]["sites"]:
        x, y = (s["x"] + ox) / 1000, (s["y"] + oy) / 1000
        a.plot(x, y, marker="^", ms=13 if s["serving"] else 9, color="#1f2933" if s["serving"] else "#9aa5b1", zorder=5, clip_on=False)
    a.add_patch(Rectangle((ox / 1000, oy / 1000), w / 1000, w / 1000, fc="#e8743b22", ec="#e8743b", lw=2))
    a.set_xlim(-2.0, rw / 1000 + 2.0)
    a.set_ylim(-3.0, rw / 1000 + 3.0)
    a.set_aspect("equal")
    a.set_xlabel("km")
    a.set_ylabel("km")
    a.set_title("LTE network (ns-3 LENA): 12 sites, 35 m masts")
    a.legend(handles=[plt.Line2D([], [], marker="^", ls="", ms=11, color="#1f2933", label="serving eNodeB"),
                      plt.Line2D([], [], marker="^", ls="", ms=8, color="#9aa5b1", label="neighbour cell (interference, handover)"),
                      Patch(fc="#f4f6f8", ec=GRID, label="5 x 5 km radio world"),
                      Patch(fc="#e8743b22", ec="#e8743b", label="this mission's search area (placed at random)")],
             loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=9)

    # right: the search area itself
    pm = prior_map(d)
    b.imshow(pm, origin="lower", extent=(0, w, 0, w), cmap=PRIOR_CMAP, vmin=0, vmax=1)
    bm = d["meta"]["block_m"]
    nb = int(d["meta"]["blocks_n"])
    for k in range(nb + 1):
        b.axvline(k * bm, color="#ffffff", lw=1.3)
        b.axhline(k * bm, color="#ffffff", lw=1.3)
        b.axvline(k * bm, color=GRID, lw=0.6)
        b.axhline(k * bm, color=GRID, lw=0.6)
    for gx in range(nb):
        for gy in range(nb):
            b.text(gx * bm + 22, gy * bm + 22, f"{chr(65 + gx)}{gy + 1}", fontsize=7.5, color=MUTED, va="bottom")
    plan = d["plans"][0]
    path = np.array(plan["path"])
    b.plot(path[:, 0], path[:, 1], color=DRONE_COLORS[plan["drone"]], lw=1.4)
    b.plot(path[0, 0], path[0, 1], "o", color=DRONE_COLORS[plan["drone"]], ms=5)
    lx, ly = d["base"]["lkp"]
    b.plot(lx, ly, marker="s", ms=9, color=INK, ls="")
    px, py = d["incident"]["person"]
    b.plot(px, py, marker="*", ms=16, color=PERSON, mec="white", mew=0.8, ls="")
    mx, my = d["incident"]["prior_mean"]
    b.plot(mx, my, marker="+", ms=13, mew=2.2, color="#8a3a12", ls="")
    b.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=8, color=INK, label="base at the last known position (3 pads, 15 m apart)"),
                      plt.Line2D([], [], marker="*", ls="", ms=13, color=PERSON, label="missing person (unknown to the drones)"),
                      plt.Line2D([], [], marker="+", ls="", ms=11, mew=2, color="#8a3a12",
                                 label=f"centre of the probability map (sigma {d['incident']['prior_sigma_m']:.0f} m)"),
                      plt.Line2D([], [], color=DRONE_COLORS[plan["drone"]], lw=1.6,
                                 label=f"one assignment: block {plan['block']}, {len(path)}-waypoint sweep, {d['meta']['swath_m']:.0f} m camera swath")],
             loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False, fontsize=9)
    b.set_xlim(0, w)
    b.set_ylim(0, w)
    b.set_xticks(np.arange(0, w + 1, 500), [f"{v / 1000:g}" for v in np.arange(0, w + 1, 500)])
    b.set_yticks(np.arange(0, w + 1, 500), [f"{v / 1000:g}" for v in np.arange(0, w + 1, 500)])
    b.set_xlabel("km")
    b.set_title("Search area: 6 x 6 blocks of 500 m, probability map")
    fig.suptitle("How a mission is set up", fontsize=14, fontweight="bold", color=INK, x=0.02, ha="left")
    fig.tight_layout()
    out = MEDIA / "environment.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}", flush=True)


# ---------------------------------------------------------------------------------------------------- timeline
def timeline(name: str = "ep09_cppo_ideal") -> None:
    d = load(name)
    ph = phases(d)
    n = d["meta"]["n_drones"]
    T = d["meta"]["steps"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    used = set()
    for i, tr in enumerate(d["drones"]):
        y = n - 1 - i
        for s, e, p in segments(tr["phase"]):
            name_p = ph[p]
            used.add(name_p)
            a.add_patch(Rectangle((s / 60, y - 0.36), (e - s) / 60, 0.72, fc=PHASE_COLORS[name_p], ec="none"))
    a.set_yticks(range(n), [f"drone {n - k}" for k in range(n)])
    a.set_ylim(-0.6, n - 0.4)
    a.set_xlim(0, T / 60)
    s = d["summary"]
    if s["found"]:
        for ax in (a, b):
            ax.axvline(s["found_s"] / 60, color=PERSON, lw=1.4, ls="--")
        a.text(s["found_s"] / 60 + 0.4, n - 0.45, f"person found {mmss(s['found_s'])}", color=PERSON, fontsize=9, va="bottom")
    a.annotate("staggered launch:\n10 s apart", (0.3, n - 1.4), xytext=(3.5, n - 0.9 - 0.9), fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    order = [p for p in PHASE_COLORS if p in used]
    fig.legend(handles=[Patch(fc=PHASE_COLORS[p], label=PHASE_LABELS[p]) for p in order], loc="upper left", bbox_to_anchor=(0.01, 0.935),
               ncol=len(order), frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.2)
    fig.suptitle(f"One {T // 60}-minute mission ({d['meta']['controller_label']}, {n} drones): every sortie, return and battery swap",
                 fontsize=12, fontweight="bold", color=INK, x=0.01, ha="left", y=0.985)
    for i, tr in enumerate(d["drones"]):
        b.plot(np.arange(T) / 60, tr["bat"], color=DRONE_COLORS[i], lw=1.3, label=f"drone {i + 1}")
    b.set_ylabel("battery %")
    b.set_ylim(-3, 103)
    b.set_xlabel("mission time (min)")
    b.grid(axis="y", color=GRID, lw=0.6)
    b.legend(loc="lower left", ncol=n, frameon=False, fontsize=8.5)
    b.set_title(f"Battery: {s['sorties']} sorties, {s['swaps']} swaps. A drone returns when its remaining flight time reaches "
                f"1.3 x its time home + landing (PX4-style reserve)", loc="left", fontsize=9.5, fontweight="normal", color=MUTED)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = MEDIA / "mission_timeline.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}", flush=True)


# ---------------------------------------------------------------------------------------------------- top-down comparison
def compare(pairs: Sequence[Tuple[str, str, str]] = (("Incident A", "ep09_cppo_ideal", "ep09_lawnmower_ideal"),
                                                     ("Incident B", "ep06_cppo_ideal", "ep06_lawnmower_ideal")),
            step_s: int = 30) -> None:
    docs = [(label, load(c), load(m)) for label, c, m in pairs]
    w = docs[0][1]["meta"]["world_m"]
    T = docs[0][1]["meta"]["steps"]
    fig, axes = plt.subplots(len(docs), 2, figsize=(9.6, 4.9 * len(docs)))
    axes = np.atleast_2d(axes)
    statics = []
    for r, (label, *ds) in enumerate(docs):
        for c, d in enumerate(ds):
            ax = axes[r, c]
            ax.imshow(prior_map(d), origin="lower", extent=(0, w, 0, w), cmap=PRIOR_CMAP, vmin=0, vmax=1, zorder=0)
            fi = first_imaged(d).T.astype(np.float64)
            cov_img = ax.imshow(np.zeros((*fi.shape, 4)), origin="lower", extent=(0, w, 0, w), zorder=1, interpolation="nearest")
            bm = d["meta"]["block_m"]
            for k in range(int(d["meta"]["blocks_n"]) + 1):
                ax.axvline(k * bm, color="white", lw=0.6, zorder=2)
                ax.axhline(k * bm, color="white", lw=0.6, zorder=2)
            lx, ly = d["base"]["lkp"]
            ax.plot(lx, ly, "s", color=INK, ms=6, zorder=6)
            px, py = d["incident"]["person"]
            person = ax.plot(px, py, marker="*", ms=17, color="none", mec=INK, mew=1.3, zorder=7)[0]
            trails = [ax.plot([], [], color=DRONE_COLORS[i], lw=1.1, alpha=0.9, zorder=4)[0] for i in range(d["meta"]["n_drones"])]
            dots = [ax.plot([], [], "o", ms=7, color=DRONE_COLORS[i], mec="white", mew=1.0, zorder=8)[0] for i in range(d["meta"]["n_drones"])]
            title = ax.set_title("", loc="left", fontsize=10.5)
            stat = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=9, color=INK, zorder=9,
                           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, w)
            ax.set_ylim(0, w)
            name = "CPPO (learned)" if d["meta"]["controller"] == "cppo" else "Lawnmower (fixed sweep)"
            statics.append(dict(d=d, fi=fi, cov=cov_img, person=person, trails=trails, dots=dots, title=title, stat=stat,
                                name=f"{label}: {name}"))
    fig.legend(handles=[Patch(fc="#e8743b", label="probability map (where the person likely is)"), Patch(fc="#1b998b", label="area imaged by a camera"),
                        plt.Line2D([], [], marker="*", ls="", ms=13, color=PERSON, mec=INK, mew=1.1, label="missing person (filled once found)")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Same incidents, same drones, same battery rules: learned policy vs fixed sweep", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97), h_pad=2.2)
    teal = np.array([*to_rgb("#1b998b"), 0.55])
    frames = []
    times = list(range(0, T, step_s)) + [T - 1]
    for t in times:
        for s in statics:
            d = s["d"]
            rgba = np.zeros((*s["fi"].shape, 4))
            rgba[s["fi"] <= t] = teal
            s["cov"].set_data(rgba)
            for i, tr in enumerate(d["drones"]):
                lo = max(0, t - 240)
                s["trails"][i].set_data(tr["x"][lo:t + 1], tr["y"][lo:t + 1])
                s["dots"][i].set_data([tr["x"][t]], [tr["y"][t]])
                s["dots"][i].set_alpha(1.0 if tr["z"][t] > 0 else 0.35)
            sm = d["summary"]
            found = sm["found"] and sm["found_s"] <= t
            s["person"].set_color(PERSON if found else "none")
            cov = d["series"]["coverage"][min(t // d["belief"]["every_s"], len(d["series"]["coverage"]) - 1)]
            s["title"].set_text(s["name"])
            s["stat"].set_text(f"{mmss(t)}   imaged {100 * cov:4.1f} %   " + (f"FOUND at {mmss(sm['found_s'])}" if found else "searching"))
        frames.append(fig_image(fig))
    plt.close(fig)
    durations = [90] * (len(frames) - 1) + [2500]
    save_gif(frames, MEDIA / "cppo_vs_lawnmower.gif", durations, keys=DRONE_COLORS + list(PHASE_COLORS.values()) + [PERSON, "#1b998b", "#e8743b", INK])


# ---------------------------------------------------------------------------------------------------- training curves
def training(root: str = "logs/v7", tiers: Sequence[str] = ("ideal", "lte_mild", "lte_medium", "lte_harsh"), n: int = 3) -> None:
    names = {"ideal": "ideal link", "lte_mild": "LTE mild", "lte_medium": "LTE medium", "lte_harsh": "LTE harsh", "lte_extreme": "LTE extreme"}
    colors = {"ideal": "#1f2933", "lte_mild": "#2f80ed", "lte_medium": "#27ae60", "lte_harsh": "#f2994a", "lte_extreme": "#eb5757"}
    rows_out: List[Dict[str, Any]] = []
    curves: Dict[str, Dict[str, Any]] = {}
    for tier in tiers:
        evals, ppos = [], []
        for f in sorted(glob.glob(str(REPO / root / f"v7_{tier}_d{n}" / "seed_*" / "run_*" / f"sar_v7_{tier}_d{n}_seed*_eval_metrics.csv"))):
            ev = list(csv.DictReader(open(f)))
            pp = list(csv.DictReader(open(f.replace("_eval_metrics.csv", "_ppo_metrics.csv"))))
            if not ev or int(ev[-1]["timesteps_total"]) < 2_500_000:
                continue                                                         # unfinished run
            evals.append(ev)
            ppos.append(pp)
            for r in ev:
                rows_out.append({"tier": tier, "seed": r["seed"], "timesteps": r["timesteps_total"], "eval_discovery": r["eval_discovery_rate"],
                                 "eval_coverage": r["eval_coverage"], "eval_missions": r["eval_episodes"]})
        if evals:
            curves[tier] = {"eval": evals, "ppo": ppos}
    if not curves:
        print("no finished training runs found: skipping training curves", flush=True)
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))

    def band(ax, runs, key, color, label, scale=1.0, xkey="timesteps_total"):
        L = min(len(r) for r in runs)
        x = np.array([float(runs[0][j][xkey]) for j in range(L)]) / 1e6
        v = np.array([[float(r[j][key]) * scale for j in range(L)] for r in runs])
        ax.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, v.mean(0), color=color, lw=1.8, label=label)

    for tier, c in curves.items():
        band(axs[0], c["eval"], "eval_discovery_rate", colors[tier], names[tier], 100)
        band(axs[1], c["eval"], "eval_coverage", colors[tier], names[tier], 100)
    ideal = curves.get("ideal") or next(iter(curves.values()))
    band(axs[2], ideal["ppo"], "explained_variance", "#9b51e0", "value function: explained variance")
    band(axs[2], ideal["ppo"], "entropy", "#56ccf2", "policy entropy (nats)")
    axs[0].set_title("Person found (% of evaluation missions)", loc="left")
    axs[1].set_title("Area imaged in 80 min (%)", loc="left")
    axs[2].set_title("Learning signals (ideal link)", loc="left")
    for ax in axs:
        ax.set_xlabel("training steps (millions)")
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    axs[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    k = len(next(iter(curves.values()))["eval"])
    fig.suptitle(f"Training, {n} drones: mean of {k} seeds (band = min-max), each point 30 evaluation missions", fontsize=11.5,
                 fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = MEDIA / "training_curves.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    with open(MEDIA / "training_curves.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        wr.writeheader()
        wr.writerows(rows_out)
    print(f"wrote {out.relative_to(REPO)} (+ training_curves.csv; tiers: {', '.join(curves)})", flush=True)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=("all", "environment", "timeline", "compare", "training"))
    a = p.parse_args(argv)
    MEDIA.mkdir(parents=True, exist_ok=True)
    jobs = {"environment": environment, "timeline": timeline, "training": training, "compare": compare}
    for name, fn in jobs.items():
        if a.what in ("all", name):
            fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
