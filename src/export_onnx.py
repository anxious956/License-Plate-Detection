"""Export the trained models to ONNX, so the installed package runs without PyTorch.

    python src/export_onnx.py                      # models/*.pt -> models/*.onnx
    python src/export_onnx.py --check benchmarks/endtoend/us

The detector is exported by Ultralytics with a dynamic input size (raw candidate boxes;
plate_reader letterboxes like Ultralytics and does the NMS). The
state classifier is exported with torch.onnx and carries its class names, input size and
normalization in the ONNX metadata, so one file is all plate_reader needs.

--check runs both versions on the OpenALPR US photos and prints how far apart they are. The .onnx
files go on the GitHub release (they are too big for git); put their SHA-256 in plate_reader/pipeline.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def export_detector(pt: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(pt))
    # the training image size (832 for ours): what YOLO(".pt").predict() uses by default
    imgsz = model.overrides.get("imgsz", 640)
    out = Path(model.export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True, opset=17))
    return Path(shutil.move(out, pt.with_suffix(".onnx"))) if out != pt.with_suffix(".onnx") else out


def export_classifier(pt: Path) -> Path:
    import onnx
    import torch

    from plate_reader.models import build_model

    ck = torch.load(pt, map_location="cpu", weights_only=True)
    model = build_model(ck["arch"], len(ck["classes"]), pretrained=False, freeze_backbone=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    h, w = ck["img_size"]
    out = pt.with_suffix(".onnx")
    torch.onnx.export(model, torch.zeros(1, 3, h, w), str(out), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    m = onnx.load(str(out))
    for key, value in {"classes": ck["classes"], "img_size": list(ck["img_size"]), "mean": list(ck["mean"]),
                       "std": list(ck["std"]), "arch": ck["arch"]}.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = key, json.dumps(value)
    onnx.save(m, str(out))
    return out


def check(openalpr: Path, models: Path) -> None:
    """Both backends on the same photos: detections, boxes and states should agree."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from eval_ocr import iou, load_openalpr
    from plate_reader.pipeline import load_classifier, load_detector, read_plates

    pt = (load_detector(models / "plate_detector.pt"), load_classifier(models / "state_classifier.pt"))
    ox = (load_detector(models / "plate_detector.onnx"), load_classifier(models / "state_classifier.onnx"))
    n_pt = n_ox = matched = same_state = 0
    ious, conf_diff = [], []
    for it in load_openalpr(openalpr):
        a = read_plates(it["img"], pt[0], classifier=pt[1], state_min_conf=0)
        b = read_plates(it["img"], ox[0], classifier=ox[1], state_min_conf=0)
        n_pt, n_ox = n_pt + len(a), n_ox + len(b)
        for p in a:
            q = max(b, key=lambda q: iou(p["box"], q["box"]), default=None)
            if q is not None and iou(p["box"], q["box"]) >= 0.5:
                matched += 1
                ious.append(iou(p["box"], q["box"]))
                conf_diff.append(abs(p["det_conf"] - q["det_conf"]))
                same_state += p["state"] == q["state"]
    print(f"plates: PyTorch {n_pt}, ONNX {n_ox}, matched {matched}; box IoU mean {np.mean(ious):.3f} "
          f"(min {np.min(ious):.3f}); confidence diff mean {np.mean(conf_diff):.4f}; "
          f"same state {same_state}/{matched}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--check", type=Path, metavar="OPENALPR_US", help="compare both versions on these photos")
    a = ap.parse_args()
    if a.check:
        check(a.check, a.models)
        return
    for f in (export_detector(a.models / "plate_detector.pt"), export_classifier(a.models / "state_classifier.pt")):
        print(f"{f}: {f.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
