"""P1: OV9281 1280x720 mono JPEG frame sizes at 4.5 cm/px, from VisDrone imagery resampled to that ground resolution."""
import glob, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
GSD = 0.045
root = Path("/home/odero/PPO_DEPLOY_BKP/detector/dataset/visdrone")
rng = np.random.default_rng(0)
out = {"gsd_m": GSD, "n": 0, "q": {}, "noise_q": {}}
sizes = {q: [] for q in (75, 85, 95)}; noisy = {q: [] for q in (75, 85, 95)}; used = []
anns = sorted((root / "VisDrone2019-DET-train" / "annotations").glob("*.txt"))
rng.shuffle(anns)
for ann in anns:
    hs = []
    for line in ann.read_text().strip().splitlines():
        v = [int(x) for x in line.strip().strip(",").split(",")[:8]]
        if v[5] == 1 and v[3] > 0 and v[7] == 0: hs.append(v[3])     # unoccluded pedestrians: box height ~ 1.7 m standing
    if len(hs) < 5: continue
    gsd_img = 1.7 / float(np.median(hs))
    if gsd_img > GSD: continue                                          # coarser than the target: would need upsampling
    im = Image.open(ann.parent.parent / "images" / (ann.stem + ".jpg")).convert("L")
    s = gsd_img / GSD
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    if im.width < 1280 or im.height < 720: continue
    l, t = (im.width - 1280) // 2, (im.height - 720) // 2
    a = np.asarray(im.crop((l, t, l + 1280, t + 720)), dtype=np.float32)
    an = np.clip(a + rng.normal(0, 2.0, a.shape), 0, 255).astype(np.uint8)
    for q in sizes:
        for arr, store in ((a.astype(np.uint8), sizes), (an, noisy)):
            b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=q); store[q].append(b.tell())
    used.append(ann.stem)
    if len(used) >= 150: break
out["n"] = len(used)
for q in sizes:
    for name, store in (("q", sizes), ("noise_q", noisy)):
        v = np.array(store[q]) / 1000
        out[name][q] = {"median_kB": round(float(np.median(v)), 1), "p10_kB": round(float(np.percentile(v, 10)), 1), "p90_kB": round(float(np.percentile(v, 90)), 1),
                        "mean_kB": round(float(v.mean()), 1), "lognorm_mu": round(float(np.log(v * 1000).mean()), 4), "lognorm_sigma": round(float(np.log(v * 1000).std()), 4)}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
