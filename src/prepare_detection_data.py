"""Convert a Pascal VOC license-plate dataset into YOLO format.

Default source: Kaggle "andrewmvd/car-plate-detection" (433 car photos, one XML
per image with <object><name>licence</name><bndbox>...</bndbox></object>).

Output layout (what Ultralytics expects):
    out_dir/
        images/{train,val,test}/*.png
        labels/{train,val,test}/*.txt   # "class cx cy w h", all normalized 0-1
        data.yaml

Usage:
    python src/prepare_detection_data.py --src /path/to/car-plate-detection --out data/plates_yolo
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES = ["license_plate"]


def find_images(src: Path) -> dict[str, Path]:
    return {p.stem: p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS}


def voc_to_yolo(xml_path: Path, img_path: Path) -> list[str]:
    """Return YOLO label lines for every box in one VOC XML file."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.findtext("width", "0")) if size is not None else 0
    h = int(size.findtext("height", "0")) if size is not None else 0
    if w <= 0 or h <= 0:  # some XMLs have missing/zero sizes: read the image instead
        with Image.open(img_path) as im:
            w, h = im.size

    lines = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue  # skip degenerate boxes
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")  # single class: plate
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder containing the VOC images + XML files")
    ap.add_argument("--out", default=Path("data/plates_yolo"), type=Path)
    ap.add_argument("--val", type=float, default=0.15, help="validation fraction")
    ap.add_argument("--test", type=float, default=0.15, help="test fraction")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images = find_images(args.src)
    xmls = sorted(args.src.rglob("*.xml"))
    pairs = [(x, images[x.stem]) for x in xmls if x.stem in images]
    if not pairs:
        raise SystemExit(f"No matching image/XML pairs found under {args.src}")

    random.Random(args.seed).shuffle(pairs)
    n_test, n_val = int(len(pairs) * args.test), int(len(pairs) * args.val)
    splits = {
        "test": pairs[:n_test],
        "val": pairs[n_test:n_test + n_val],
        "train": pairs[n_test + n_val:],
    }

    if args.out.exists():
        shutil.rmtree(args.out)
    n_boxes = 0
    for split, items in splits.items():
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        for xml_path, img_path in items:
            lines = voc_to_yolo(xml_path, img_path)
            n_boxes += len(lines)
            shutil.copy2(img_path, args.out / "images" / split / img_path.name)
            (args.out / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(lines))

    data_yaml = {
        "path": str(args.out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(CLASS_NAMES)},
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    print(f"Converted {len(pairs)} images, {n_boxes} boxes -> {args.out}")
    for split, items in splits.items():
        print(f"  {split:5s}: {len(items)} images")
    print(f"data.yaml: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
