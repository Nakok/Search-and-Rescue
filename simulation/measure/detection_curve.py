"""P1: the detection probability the v7 sensing uses, pd(pixels across a person), measured -- not assumed.

    python simulation/measure/detection_curve.py --weights runs/person_yolov9t/weights/best.pt --visdrone visdrone --out detection_curve.json

The detector: YOLOv9-tiny fine-tuned on VisDrone2019-DET-train, one class (pedestrian + people). The test: VisDrone2019-DET-val (548 images), each
converted to GRAYSCALE (the OV9281 is a monochrome sensor) and run at 1280 px -- the long side of the camera's frame, so a box's width at the
detector's input is its width in the camera frame. A ground-truth person (VisDrone category 1 or 2, truncation 0, occlusion < 2) counts as detected
if a prediction with confidence >= --conf overlaps it with IoU >= 0.3 (tiny objects: the usual 0.5 is too strict for 8-15 px boxes). Recall is binned
by the box WIDTH (a person's shoulder width ~0.5 m is the size a nadir camera sees). The curve written is the binned recall made monotone
(isotonic), with each bin's count; precision at the same threshold is reported (false alarms cost an operator's time, not discovery: the
simulation takes a detection as confirmed by the operator).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [n,4], b [m,4] xyxy -> [n,m]."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: the closest non-decreasing sequence (weighted)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)), wts.append(float(wi)), cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wsum = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / max(wsum, 1e-12)
            c = cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [wsum], [c]
    return np.repeat(vals, cnt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--visdrone", required=True, help="the directory holding VisDrone2019-DET-val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(a.weights)
    root = Path(a.visdrone) / "VisDrone2019-DET-val"
    edges = np.arange(0, 42, 2.0)
    hit = np.zeros(len(edges) - 1)
    tot = np.zeros(len(edges) - 1)
    tp_pred = n_pred = 0
    t0 = time.time()
    anns = sorted((root / "annotations").glob("*.txt"))
    for k, ann in enumerate(anns):
        img = Image.open(root / "images" / (ann.stem + ".jpg")).convert("L").convert("RGB")
        W, H = img.size
        s = a.imgsz / max(W, H)
        gt, ign = [], []
        for line in ann.read_text().strip().splitlines():
            v = [int(x) for x in line.strip().strip(",").split(",")[:8]]
            x, y, w, h, _, cat, trunc, occ = v
            if w <= 0 or h <= 0:
                continue
            if cat in (1, 2) and trunc == 0 and occ < 2:
                gt.append([x, y, x + w, y + h])
            elif cat in (0, 1, 2):
                ign.append([x, y, x + w, y + h])      # ignored regions and occluded / truncated people: neither hits nor false alarms
        res = model.predict(img, imgsz=a.imgsz, conf=a.conf, iou=0.6, verbose=False, max_det=1000)[0]
        pred = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        g = np.asarray(gt, dtype=float).reshape(-1, 4)
        widths = (g[:, 2] - g[:, 0]) * s
        matched_pred = np.zeros(len(pred), dtype=bool)
        if len(g) and len(pred):
            m = iou(g, pred)
            for gi in np.argsort(-m.max(axis=1)):
                pj = int(np.argmax(np.where(matched_pred, -1, m[gi])))
                if m[gi, pj] >= 0.3 and not matched_pred[pj]:
                    matched_pred[pj] = True
                    b = np.searchsorted(edges, widths[gi], side="right") - 1
                    if 0 <= b < len(hit):
                        hit[b] += 1
        for w in widths:
            b = np.searchsorted(edges, w, side="right") - 1
            if 0 <= b < len(tot):
                tot[b] += 1
        if len(pred):
            unmatched = ~matched_pred
            if ign and unmatched.any():
                near_ign = iou(pred[unmatched], np.asarray(ign, dtype=float)).max(axis=1) >= 0.3
                n_pred += int(matched_pred.sum() + (~near_ign).sum())
            else:
                n_pred += int(len(pred))
            tp_pred += int(matched_pred.sum())
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(anns)} images, {time.time() - t0:.0f} s", flush=True)
    rec = np.where(tot > 0, hit / np.maximum(tot, 1), np.nan)
    ok = tot >= 20
    centers = 0.5 * (edges[:-1] + edges[1:])
    mono = isotonic(rec[ok], tot[ok])
    px = np.concatenate([[0.0], centers[ok], [60.0]])
    rc = np.concatenate([[0.0], mono, [mono[-1]]])
    out = {"px": px.round(2).tolist(), "recall": rc.round(4).tolist(), "bins": {"edges_px": edges.tolist(), "persons": tot.astype(int).tolist(),
                                                                                  "detected": hit.astype(int).tolist(), "recall_raw": np.round(rec, 4).tolist()},
           "precision": tp_pred / max(n_pred, 1), "conf": a.conf, "imgsz": a.imgsz, "iou_match": 0.3, "grayscale": True,
           "source": f"YOLOv9-tiny VisDrone person, {a.label or Path(a.weights).name}, val gray {a.imgsz}px", "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("px", "recall", "precision", "source")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
