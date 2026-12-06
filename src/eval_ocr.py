"""How often does the full pipeline (detect -> crop -> OCR) read a plate exactly right?

Uses the OpenALPR US end-to-end benchmark: 222 US car photos, each labelled with its plate box
and plate text. None of them are used for training. For each photo the detector's box that
overlaps the labelled box best (IoU >= 0.5) is cropped exactly as pipeline.py crops it, then
read by each OCR engine.

    git clone --depth 1 https://github.com/openalpr/benchmarks
    python src/eval_ocr.py --detector models/plate_detector.pt --openalpr benchmarks/endtoend/us

Writes one row per OCR engine to results/ocr_eval.csv.
"""
from __future__ import annotations

import argparse
import collections
import re
import time
from pathlib import Path

import cv2
import pandas as pd

from plate_reader.pipeline import FAST_OCR_MODEL, OCR_ENGINES, PlateOCR, load_detector, read_plates


def norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_openalpr(folder: Path) -> list[dict]:
    """Each <photo>.txt holds one tab-separated line: file, x, y, width, height, plate text."""
    items = []
    for txt in sorted(folder.glob("*.txt")):
        name, x, y, w, h, plate = txt.read_text().strip().split("\t")[:6]
        img = cv2.imread(str(folder / name))
        if img is None:
            continue
        x, y, w, h = map(int, (x, y, w, h))
        items.append({"name": name, "img": img, "box": [x, y, x + w, y + h], "plate": norm(plate)})
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", default="models/plate_detector.pt")
    ap.add_argument("--openalpr", required=True, type=Path, help="benchmarks/endtoend/us folder")
    ap.add_argument("--engines", nargs="+", choices=OCR_ENGINES, default=list(OCR_ENGINES))
    ap.add_argument("--ocr-model", default=FAST_OCR_MODEL, help="fast-plate-ocr model name")
    ap.add_argument("--out", type=Path, default=Path("results/ocr_eval.csv"))
    a = ap.parse_args()

    detector = load_detector(a.detector)
    items = load_openalpr(a.openalpr)
    if not items:
        raise SystemExit(f"no labelled photos found in {a.openalpr}")

    for it in items:  # detect once, then every OCR engine reads the same crops
        plates = read_plates(it["img"], detector)
        best = max(plates, key=lambda p: iou(p["box"], it["box"]), default=None)
        it["crop"] = best["crop"] if best is not None and iou(best["box"], it["box"]) >= 0.5 else None
    found = sum(it["crop"] is not None for it in items)
    print(f"{len(items)} photos, plate found in {found} ({found / len(items):.1%})")

    rows = []
    for engine in a.engines:
        ocr = PlateOCR(engine, a.ocr_model)
        ocr(items[0]["crop"] if items[0]["crop"] is not None else items[0]["img"])  # warm-up
        exact = exact_found = 0
        cer_sum, seconds = 0.0, 0.0
        confusions = collections.Counter()
        for it in items:
            if it["crop"] is None:
                pred = ""
            else:
                t = time.perf_counter()
                pred, _ = ocr(it["crop"])
                seconds += time.perf_counter() - t
            gt = it["plate"]
            exact += pred == gt
            exact_found += pred == gt and it["crop"] is not None
            cer_sum += min(1.0, edit_distance(pred, gt) / max(1, len(gt)))
            if len(pred) == len(gt):
                confusions.update(f"{g}->{p}" for g, p in zip(gt, pred) if g != p)
        n = len(items)
        row = {
            "engine": engine,
            "model": a.ocr_model if engine == "fast" else "easyocr en",
            "photos": n,
            "plates_found": found,
            "exact": exact,
            "exact_pct": round(100 * exact / n, 1),
            "exact_pct_of_found": round(100 * exact_found / max(1, found), 1),
            "CER_pct": round(100 * cer_sum / n, 1),
            "ocr_ms_per_plate": round(1000 * seconds / max(1, found), 1),
            "top_confusions": ", ".join(f"{k} ({v})" for k, v in confusions.most_common(6)),
        }
        rows.append(row)
        print(f"{engine}: {exact}/{n} plates exactly right ({row['exact_pct']}%), "
              f"character error rate {row['CER_pct']}%, {row['ocr_ms_per_plate']} ms/plate; "
              f"most common mix-ups: {row['top_confusions'] or '-'}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
