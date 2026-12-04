"""Prepare license-plate detection data in the YOLO layout Ultralytics expects.

Supported sources (--format):
  yolo      already-YOLO data with train/val/test folders, e.g. Kaggle
            "fareselmenshawii/large-license-plate-dataset" (25,500 / 1,000 / 400 images).
            --train-size N keeps a random N training images (val/test stay complete),
            which is how the tuning sweep and the data-size experiment get smaller sets.
  voc       Pascal VOC XML, e.g. Kaggle "andrewmvd/car-plate-detection" (433 images),
            randomly split into train/val/test.
  openalpr  OpenALPR benchmark folder (github.com/openalpr/benchmarks, endtoend/us:
            222 US car photos; one "file<TAB>x<TAB>y<TAB>w<TAB>h<TAB>TEXT" .txt per image).
            Everything goes to the test split: it is only used as an extra US test set.

All classes are merged into one: 0 = license_plate.

Output:
    out_dir/images/{train,val,test}/   (symlinks to the source images where possible)
    out_dir/labels/{train,val,test}/*.txt
    out_dir/data.yaml

Usage:
    python src/prepare_detection_data.py --format yolo --src <download> --out data/lp_5k --train-size 5000
    python src/prepare_detection_data.py --format voc --src <download> --out data/andrewmvd
    python src/prepare_detection_data.py --format openalpr --src benchmarks/endtoend/us --out data/openalpr_us
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


# ----------------------------------------------------------------------------- readers
# Each reader returns {split: [(image_path, [yolo label lines]), ...]}.

def read_yolo(src: Path, **_) -> dict[str, list]:
    images = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS]
    labels = {(_split_of(p), p.stem): p for p in src.rglob("*.txt") if _split_of(p) is not None}
    out: dict[str, list] = {"train": [], "val": [], "test": []}
    for img in images:
        split = _split_of(img)
        if split is None:
            continue
        lines = []
        lab = labels.get((split, img.stem))
        if lab is not None:
            for row in lab.read_text().split("\n"):
                parts = row.split()
                if len(parts) >= 5:  # "cls cx cy w h [extra columns]" -> single class 0
                    cx, cy, w, h = (float(v) for v in parts[1:5])
                    if w > 0 and h > 0:
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        out[split].append((img, lines))  # no label file = background image (no plates)
    return out


def read_voc(src: Path, val: float, test: float, seed: int, **_) -> dict[str, list]:
    images = {p.stem: p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS}
    pairs = [(images[x.stem], _voc_lines(x, images[x.stem])) for x in sorted(src.rglob("*.xml")) if x.stem in images]
    return _random_split(pairs, val, test, seed)


def read_openalpr(src: Path, **_) -> dict[str, list]:
    items = []
    for txt in sorted(src.rglob("*.txt")):
        lines = []
        for row in txt.read_text().strip().split("\n"):
            parts = row.split()
            if len(parts) < 5:
                continue
            img = txt.with_name(parts[0])
            if not img.exists():
                continue
            x, y, w, h = (float(v) for v in parts[1:5])  # top-left x/y, width, height in pixels
            with Image.open(img) as im:
                iw, ih = im.size
            lines.append(_to_yolo(x, y, x + w, y + h, iw, ih))
        if lines:
            items.append((img, [line for line in lines if line]))
    return {"train": [], "val": [], "test": items}


READERS = {"yolo": read_yolo, "voc": read_voc, "openalpr": read_openalpr}


# ----------------------------------------------------------------------------- helpers

def _split_of(p: Path) -> str | None:
    for part in reversed(p.parts[:-1]):
        if part.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[part.lower()]
    return None


def _to_yolo(x1, y1, x2, y2, w, h) -> str | None:
    x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None  # degenerate box
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def _voc_lines(xml_path: Path, img_path: Path) -> list[str]:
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
        line = _to_yolo(*(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")), w, h)
        if line:
            lines.append(line)
    return lines


def _random_split(pairs: list, val: float, test: float, seed: int) -> dict[str, list]:
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n_test, n_val = int(len(pairs) * test), int(len(pairs) * val)
    return {"test": pairs[:n_test], "val": pairs[n_test:n_test + n_val], "train": pairs[n_test + n_val:]}


def _place(src: Path, dst: Path, link: bool) -> None:
    """Symlink (fast, no extra disk) when allowed, otherwise copy."""
    if link:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:  # e.g. Windows without developer mode
            pass
    shutil.copy2(src, dst)


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="downloaded dataset folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--format", choices=list(READERS), default="yolo")
    ap.add_argument("--train-size", type=int, help="keep only N random training images")
    ap.add_argument("--val", type=float, default=0.15, help="voc only: validation fraction")
    ap.add_argument("--test", type=float, default=0.15, help="voc only: test fraction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    args = ap.parse_args()

    splits = READERS[args.format](args.src, val=args.val, test=args.test, seed=args.seed)
    if not any(splits.values()):
        raise SystemExit(f"No images with annotations found under {args.src} (format={args.format})")
    for k in splits:
        splits[k].sort(key=lambda t: str(t[0]))
    if args.train_size and args.train_size < len(splits["train"]):
        splits["train"] = random.Random(args.seed).sample(splits["train"], args.train_size)

    if args.out.exists():
        shutil.rmtree(args.out)
    for split, items in splits.items():
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        for img, lines in items:
            _place(img, args.out / "images" / split / img.name, link=not args.copy)
            (args.out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))

    # Ultralytics wants train + val keys; for a test-only set point them at the test images.
    has = {s: bool(items) for s, items in splits.items()}
    data_yaml = {
        "path": str(args.out.resolve()),
        "train": "images/train" if has["train"] else "images/test",
        "val": "images/val" if has["val"] else "images/test",
        "test": "images/test" if has["test"] else "images/val",
        "names": {0: "license_plate"},
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    print(f"{args.format} data from {args.src} -> {args.out}")
    for split, items in splits.items():
        n_boxes = sum(len(lines) for _, lines in items)
        n_bg = sum(1 for _, lines in items if not lines)
        print(f"  {split:5s}: {len(items):6d} images, {n_boxes:6d} plates, {n_bg} without plates")
    print(f"data.yaml: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
