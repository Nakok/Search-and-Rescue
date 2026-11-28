"""VisDrone2019-DET -> YOLO, one class 'person' (VisDrone 1 pedestrian + 2 people). Ignored regions (category 0) are greyed out so they are not negatives."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for split, name in (("VisDrone2019-DET-train", "train"), ("VisDrone2019-DET-val", "val")):
    (dst / "images" / name).mkdir(parents=True, exist_ok=True); (dst / "labels" / name).mkdir(parents=True, exist_ok=True)
    n = 0
    for ann in sorted((src / split / "annotations").glob("*.txt")):
        img = src / split / "images" / (ann.stem + ".jpg")
        im = Image.open(img); W, H = im.size
        rows, ign = [], []
        for line in ann.read_text().strip().splitlines():
            v = [int(x) for x in line.strip().strip(",").split(",")[:8]]
            x, y, w, h, score, cat = v[:6]
            if w <= 0 or h <= 0: continue
            if cat == 0: ign.append((x, y, x + w, y + h))
            elif cat in (1, 2): rows.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        out = dst / "images" / name / img.name
        if ign:
            im = im.convert("RGB"); d = ImageDraw.Draw(im)
            for b in ign: d.rectangle(b, fill=(114, 114, 114))
            im.save(out, quality=95)
        else:
            out.unlink(missing_ok=True); out.symlink_to(img)
        (dst / "labels" / name / (ann.stem + ".txt")).write_text("\n".join(rows))
        n += 1
    print(name, n, flush=True)
(dst / "data.yaml").write_text(f"path: {dst}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
