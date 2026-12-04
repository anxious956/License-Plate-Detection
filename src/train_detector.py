"""Train and evaluate one YOLO license-plate detector (Ultralytics).

Every run is evaluated on the held-out TEST split and appended as one row to
results/detector_experiments.csv, so baseline and tuned runs can be compared.

Usage:
    python src/train_detector.py --data data/plates_yolo/data.yaml --name baseline
    python src/train_detector.py --data ... --model yolo11s.pt --imgsz 832 --lr0 0.005
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from sweep_utils import append_row

# Augmentation presets compared during tuning. Values are Ultralytics train() args.
AUGMENT_PRESETS = {
    # Nothing: shows how much augmentation helps on a small dataset.
    "none": dict(mosaic=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                 translate=0.0, scale=0.0),
    # Ultralytics defaults.
    "default": {},
    # Stronger geometry + lighting, closer to real roadside camera footage.
    "heavy": dict(degrees=10.0, shear=2.0, perspective=0.0005, scale=0.7,
                  translate=0.15, hsv_v=0.6, mixup=0.15, copy_paste=0.0),
}

DEFAULTS = dict(
    model="yolo11n.pt", epochs=50, imgsz=640, batch=16, lr0=0.01,
    optimizer="SGD", augment="default", patience=20, seed=42,
)


def run_experiment(name: str, data: str, params: dict, project: str = "runs/detect",
                   results_csv: str = "results/detector_experiments.csv",
                   group: str = "-", changed: str = "-", device=None, workers: int = 8,
                   plots: bool = True, amp: bool = True, extra_test: str | None = None) -> dict:
    """Train one detector and score it on the test split.

    `params` may contain `data` to train on a different dataset than the default
    (used by the data-size experiment); it must share the same val/test images.
    `extra_test` is an optional second test set (e.g. the 222 OpenALPR US photos).
    """
    from ultralytics import YOLO  # imported here so --help works without it

    p = {**DEFAULTS, **params}
    data = p.pop("data", None) or data
    if p["augment"] not in AUGMENT_PRESETS:
        raise ValueError(f"augment must be one of {list(AUGMENT_PRESETS)}")

    t0 = time.time()
    save_dir = Path(project) / name
    last = save_dir / "weights" / "last.pt"
    resumed = False
    if last.exists():
        # A previous attempt was cut off (e.g. Colab disconnected): continue from the last epoch
        # instead of starting over. Ultralytics restores all original settings from the checkpoint.
        print(f"[{name}] found {last}, resuming the interrupted training", flush=True)
        try:
            YOLO(str(last)).train(resume=True, workers=workers)
            resumed = True
        except AssertionError as ex:  # "training ... is finished, nothing to resume"
            print(f"[{name}] nothing to resume ({ex}); evaluating the saved weights", flush=True)
            resumed = True
    if not resumed:
        model = YOLO(p["model"])  # *.pt = COCO-pretrained, *.yaml = random init (from scratch)
        model.train(
            data=data, epochs=p["epochs"], imgsz=p["imgsz"], batch=p["batch"],
            lr0=p["lr0"], optimizer=p["optimizer"],  # explicit optimizer, otherwise "auto" ignores lr0
            patience=p["patience"], seed=p["seed"], deterministic=True,
            project=project, name=name, exist_ok=True, device=device, workers=workers,
            plots=plots, amp=amp, verbose=False,
            **AUGMENT_PRESETS[p["augment"]],
        )
        save_dir = Path(model.trainer.save_dir)
    train_min = (time.time() - t0) / 60  # only the part trained in this session when resumed
    best = save_dir / "weights" / "best.pt"

    # Final numbers come from the TEST split, which training never saw.
    best_model = YOLO(str(best))
    m = best_model.val(data=data, split="test", imgsz=p["imgsz"], batch=p["batch"],
                       device=device, plots=plots, project=project, name=f"{name}_test",
                       exist_ok=True, verbose=False)
    extra = {}
    if extra_test:  # a dataset the model never saw any part of (different source)
        u = best_model.val(data=extra_test, split="test", imgsz=p["imgsz"], batch=p["batch"],
                           device=device, plots=plots, project=project, name=f"{name}_us_test",
                           exist_ok=True, verbose=False)
        extra = {"us_mAP50": round(float(u.box.map50), 4), "us_mAP50_95": round(float(u.box.map), 4),
                 "us_recall": round(float(u.box.mr), 4)}

    row = {
        "name": name, "group": group, "changed": changed,
        "train_images": _count_train_images(data),
        "model": p["model"], "epochs": p["epochs"], "imgsz": p["imgsz"], "batch": p["batch"],
        "lr0": p["lr0"], "optimizer": p["optimizer"], "augment": p["augment"],
        "best_epoch": _best_epoch(save_dir),
        "test_mAP50": round(float(m.box.map50), 4),
        "test_mAP50_95": round(float(m.box.map), 4),
        "test_precision": round(float(m.box.mp), 4),
        "test_recall": round(float(m.box.mr), 4),
        **extra,
        "inference_ms_per_img": round(float(m.speed["inference"]), 2),
        "params_M": round(sum(x.numel() for x in best_model.model.parameters()) / 1e6, 2),
        "train_minutes": round(train_min, 1), "resumed": resumed,
        "run_dir": str(save_dir),
    }
    append_row(results_csv, row)
    # Keep each run's per-epoch curves next to the CSV so plots survive deleting runs/.
    curves_dir = Path(results_csv).parent / "detector_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    if (save_dir / "results.csv").exists():
        shutil.copy2(save_dir / "results.csv", curves_dir / f"{_safe(name)}.csv")
    print(json.dumps(row, indent=2))
    return row


def _count_train_images(data_yaml: str):
    import yaml
    try:
        cfg = yaml.safe_load(Path(data_yaml).read_text())
        root = Path(cfg.get("path", Path(data_yaml).parent))
        return sum(1 for _ in (root / cfg["train"]).iterdir())
    except Exception:
        return None


def _best_epoch(save_dir: Path):
    import pandas as pd
    f = save_dir / "results.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    col = "metrics/mAP50-95(B)"
    return int(df.loc[df[col].idxmax(), "epoch"]) if col in df else None


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--model", default=DEFAULTS["model"], help="yolo11n.pt / yolo11s.pt / yolo11n.yaml (scratch) ...")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--lr0", type=float, default=DEFAULTS["lr0"])
    ap.add_argument("--optimizer", default=DEFAULTS["optimizer"], choices=["SGD", "Adam", "AdamW"])
    ap.add_argument("--augment", default=DEFAULTS["augment"], choices=list(AUGMENT_PRESETS))
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--results-csv", default="results/detector_experiments.csv")
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu, ...")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--extra-test", help="data.yaml of a second test set, e.g. data/openalpr_us/data.yaml")
    a = ap.parse_args()

    params = {k: getattr(a, k) for k in DEFAULTS}
    run_experiment(a.name, a.data, params, project=a.project, results_csv=a.results_csv,
                   device=a.device, workers=a.workers, plots=not a.no_plots, amp=not a.no_amp,
                   extra_test=a.extra_test)


if __name__ == "__main__":
    main()
