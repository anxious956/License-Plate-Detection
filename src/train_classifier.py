"""Fine-tune a CNN to classify which US state/territory a cropped plate is from.

Dataset: Kaggle "gpiosenka/us-license-plates-image-classification" ("new plates"
folder): train/ valid/ test/ with one sub-folder per class (56 classes, 224x128 crops).

Every run appends one row (test accuracy, macro-F1, ...) to
results/classifier_experiments.csv and saves its per-epoch history.

Usage:
    python src/train_classifier.py --data "data/new plates" --name baseline
    python src/train_classifier.py --data ... --arch resnet50 --lr 3e-4 --augment strong
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from plate_reader.models import build_model  # noqa: F401  (shared with inference)
from sweep_utils import append_row

ARCHS = ["resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_large", "convnext_tiny"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics

DEFAULTS = dict(
    arch="resnet18", pretrained=True, freeze_backbone=False, epochs=15, batch=64,
    lr=1e-3, weight_decay=1e-4, label_smoothing=0.0, augment="light",
    img_h=128, img_w=224, patience=5, seed=42,
)


class ZoomOut:
    """Add a border of random width and color around the plate, like the bumper or the plate frame
    that the detector's box (+5% margin) includes."""

    def __init__(self, max_frac: float = 0.2, p: float = 0.7):
        self.max_frac, self.p = max_frac, p

    def __call__(self, im):
        from PIL import ImageOps
        if random.random() > self.p:
            return im
        w, h = im.size
        pads = [int(random.uniform(0, self.max_frac) * s) for s in (w, h, w, h)]
        shade = random.randint(0, 150)
        color = tuple(min(255, max(0, shade + random.randint(-25, 25))) for _ in range(3))
        return ImageOps.expand(im, border=tuple(pads), fill=color)


class FrameBand:
    """Cover the top or bottom strip of the plate, like a dealer's plate frame hiding the state name
    or slogan. Makes the model also learn the plate's colors and layout, not only the printed name."""

    def __init__(self, p: float = 0.35):
        self.p = p

    def __call__(self, im):
        from PIL import ImageDraw
        if random.random() > self.p:
            return im
        im = im.copy()
        w, h = im.size
        band = int(random.uniform(0.08, 0.25) * h)
        y0 = 0 if random.random() < 0.5 else h - band
        shade = random.choice([random.randint(0, 60), random.randint(180, 255)])
        ImageDraw.Draw(im).rectangle([0, y0, w, y0 + band], fill=(shade,) * 3)
        return im


class LowRes:
    """Shrink to a random small height and scale back up: most plates the detector finds are only
    40-130 px tall, far below the classifier's 128x224 input."""

    def __init__(self, min_h: int = 20, max_h: int = 90, p: float = 0.8):
        self.min_h, self.max_h, self.p = min_h, max_h, p

    def __call__(self, im):
        from PIL import Image
        if random.random() > self.p:
            return im
        w, h = im.size
        th = random.randint(self.min_h, self.max_h)
        if th >= h:
            return im
        small = im.resize((max(1, round(w * th / h)), th), Image.BILINEAR, reducing_gap=2.0)
        return small.resize((w, h), random.choice([Image.BILINEAR, Image.BICUBIC, Image.NEAREST]))


class Jpeg:
    """Re-save at a random low JPEG quality (blocky compression artifacts, as in camera footage)."""

    def __init__(self, q: tuple[int, int] = (15, 80), p: float = 0.5):
        self.q, self.p = q, p

    def __call__(self, im):
        import io
        from PIL import Image
        if random.random() > self.p:
            return im
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=random.randint(*self.q))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def build_transforms(augment: str, size: tuple[int, int]):
    # NOTE: no horizontal flip. A mirrored plate has backwards text and is not a real plate.
    aug = {
        "none": [],
        "light": [
            transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(1.5, 2.0)),
            transforms.ColorJitter(0.2, 0.2, 0.2),
        ],
        "strong": [
            transforms.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(1.4, 2.1)),
            transforms.RandomPerspective(distortion_scale=0.25, p=0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(0.4, 0.4, 0.4),  # no hue shift: plate color is a key state cue
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        ],
        # Make clean close-up plate photos look like the plates our detector cuts out of car photos.
        "realistic": [
            transforms.RandomPerspective(distortion_scale=0.3, p=0.6),
            transforms.RandomRotation(6),
            FrameBand(p=0.35),
            ZoomOut(max_frac=0.2, p=0.7),
            transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(1.4, 2.1)),
            LowRes(min_h=20, max_h=90, p=0.8),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.2, 1.8))], p=0.4),
            Jpeg(q=(15, 80), p=0.5),
            transforms.ColorJitter(0.5, 0.5, 0.3),  # no hue shift: plate color is a key state cue
        ],
    }[augment]
    to_tensor = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train_tf = transforms.Compose([transforms.Resize(size), *aug, *to_tensor])
    eval_tf = transforms.Compose([transforms.Resize(size), *to_tensor])
    return train_tf, eval_tf


def find_split(root: Path, names: list[str]) -> Path:
    for n in names:
        if (root / n).is_dir():
            return root / n
    raise SystemExit(f"None of {names} found in {root}")


def subset(ds, frac: float, seed: int):
    if frac >= 1.0:
        return ds
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return Subset(ds, idx[: max(1, int(len(idx) * frac))])


def evaluate(model, loader, device, criterion=None):
    model.eval()
    preds, labels, loss_sum = [], [], 0.0
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            if criterion is not None:
                loss_sum += criterion(out.float(), y).item() * len(y)
            preds.append(out.argmax(1).cpu())
            labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return (preds == labels).mean(), loss_sum / len(labels), preds, labels


ALIASES = {"HAWAI": "HAWAII", "MISSIPPI": "MISSISSIPPI"}  # spelling in the gpiosenka folders


def norm_state(name: str) -> str:
    """'New Hampshire', 'NEW HAMPSHIRE', 'NewHampshire' -> 'NEWHAMPSHIRE'."""
    key = "".join(c for c in name.upper() if c.isalpha())
    return ALIASES.get(key, key)


class ExternalStates(torch.utils.data.Dataset):
    """A different state dataset (e.g. Kaggle tolgadincer/us-license-plates, `data/<State>/*.jpg`),
    with its folder names mapped onto our class indices. Used to test how well the classifier
    works on plates from another source than it was trained on."""

    def __init__(self, root: str, classes: list[str], tf, exclude_like: str | Path | None = None):
        index = {norm_state(c): i for i, c in enumerate(classes)}
        self.items, self.skipped = [], []
        for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            if norm_state(d.name) not in index:
                self.skipped.append(d.name)
                continue
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.items.append((f, index[norm_state(d.name)]))
        # Drop near-duplicates of training images (~2% of tolgadincer also appears in gpiosenka train),
        # otherwise the "other dataset" score is partly measured on images the model trained on.
        self.n_excluded = 0
        if exclude_like is not None:
            seen = set(_hashes(Path(exclude_like)).values())
            ext = _hashes(Path(root))
            before = len(self.items)
            self.items = [(f, y) for f, y in self.items if ext.get(str(f)) not in seen]
            self.n_excluded = before - len(self.items)
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return self.tf(load_image(f)), y


def load_image(f, size=(448, 256)):
    """Open an image fast and safely. Some external photos are >100 megapixels: allow them, and let
    the JPEG decoder downscale while decoding (draft mode) instead of decoding full size."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(f)
    im.draft("RGB", size)
    return im.convert("RGB")


_HASH_CACHE: dict[str, dict[str, int]] = {}


def _hashes(root: Path) -> dict[str, int]:
    """64-bit difference hash per image under `root` (cached per process: tune.py reuses it for every run)."""
    key = str(root.resolve())
    if key not in _HASH_CACHE:
        out = {}
        for f in sorted(root.rglob("*")):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                try:
                    g = load_image(f, (64, 64)).convert("L").resize((9, 8))
                    px = list(g.getdata())
                    out[str(f)] = sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])
                except Exception:  # noqa: BLE001  (unreadable file: keep it, just no hash)
                    pass
        _HASH_CACHE[key] = out
    return _HASH_CACHE[key]


def run_experiment(name: str, data: str, params: dict, out_dir: str = "runs/classify",
                   results_csv: str = "results/classifier_experiments.csv",
                   group: str = "-", changed: str = "-", workers: int = 4,
                   data_fraction: float = 1.0, extra_test: str | None = None) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    p = {**DEFAULTS, **params}
    torch.manual_seed(p["seed"]); random.seed(p["seed"]); np.random.seed(p["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(data)
    size = (p["img_h"], p["img_w"])
    train_tf, eval_tf = build_transforms(p["augment"], size)

    train_ds = datasets.ImageFolder(find_split(root, ["train"]), train_tf)
    val_ds = datasets.ImageFolder(find_split(root, ["valid", "val"]), eval_tf)
    test_ds = datasets.ImageFolder(find_split(root, ["test"]), eval_tf)
    assert train_ds.classes == val_ds.classes == test_ds.classes, "class folders differ between splits"
    classes = train_ds.classes

    kw = dict(batch_size=p["batch"], num_workers=workers, pin_memory=device.type == "cuda")
    # Training workers stay alive between epochs (on Windows restarting them costs ~20 s per epoch).
    # valid/ and test/ are small (280 images each): read them in the main process, so no second set of
    # worker processes competes for RAM.
    train_dl = DataLoader(subset(train_ds, data_fraction, p["seed"]), shuffle=True, drop_last=True,
                          persistent_workers=workers > 0, **kw)
    val_dl = DataLoader(val_ds, **{**kw, "num_workers": 0})
    test_dl = DataLoader(test_ds, **{**kw, "num_workers": 0})

    model = build_model(p["arch"], len(classes), p["pretrained"], p["freeze_backbone"]).to(device)
    trainable = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p["lr"], epochs=p["epochs"],
                                                steps_per_epoch=len(train_dl), pct_start=0.2)
    criterion = nn.CrossEntropyLoss(label_smoothing=p["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    run_dir = Path(out_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best.pt"
    history, best_acc, best_epoch, bad_epochs = [], -1.0, 0, 0
    t0 = time.time()

    for epoch in range(1, p["epochs"] + 1):
        model.train()
        tr_loss, tr_correct, n = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += loss.item() * len(y)
            tr_correct += (out.argmax(1) == y).sum().item()
            n += len(y)

        val_acc, val_loss, _, _ = evaluate(model, val_dl, device, criterion)
        history.append({"epoch": epoch, "train_loss": tr_loss / n, "train_acc": tr_correct / n,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": sched.get_last_lr()[0]})
        print(f"[{name}] epoch {epoch:2d}/{p['epochs']}  train_loss {tr_loss / n:.3f}  "
              f"train_acc {tr_correct / n:.3f}  val_loss {val_loss:.3f}  val_acc {val_acc:.3f}")

        if val_acc > best_acc:
            best_acc, best_epoch, bad_epochs = val_acc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "arch": p["arch"], "classes": classes,
                        "img_size": size, "mean": MEAN, "std": STD}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= p["patience"]:
                print(f"[{name}] early stop: no val improvement for {p['patience']} epochs")
                break

    train_min = (time.time() - t0) / 60
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    curves_dir = Path(results_csv).parent / "classifier_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(curves_dir / f"{_safe(name)}.csv", index=False)

    del train_dl  # stop the training workers before evaluating
    # Evaluate the best checkpoint on the TEST split.
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state_dict"])
    test_acc, _, preds, labels = evaluate(model, test_dl, device)
    macro_f1 = f1_score(labels, preds, average="macro")
    (run_dir / "classification_report.txt").write_text(
        classification_report(labels, preds, labels=range(len(classes)), target_names=classes, zero_division=0))
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(run_dir / "confusion_matrix.csv")

    # Inference speed on one batch (ms per image).
    x = next(iter(test_dl))[0].to(device)
    model.eval()
    with torch.no_grad():
        model(x)  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / len(x)

    extra = {}
    if extra_test:  # plates from a different dataset: does the model generalize?
        ext = ExternalStates(extra_test, classes, eval_tf, exclude_like=find_split(root, ["train"]))
        if ext.skipped:
            print(f"[{name}] external test: no matching class for {ext.skipped}")
        print(f"[{name}] external test: {len(ext)} images "
              f"({ext.n_excluded} near-duplicates of training images removed)", flush=True)
        # main process only: the persistent training workers are still alive and RAM can be tight
        ext_acc, _, ext_preds, ext_labels = evaluate(model, DataLoader(ext, **{**kw, "num_workers": 0}), device)
        extra = {"external_acc": round(float(ext_acc), 4),
                 "external_macro_f1": round(float(f1_score(ext_labels, ext_preds, average="macro")), 4),
                 "external_images": len(ext), "external_dupes_removed": ext.n_excluded}

    row = {
        "name": name, "group": group, "changed": changed,
        **{k: p[k] for k in ("arch", "pretrained", "freeze_backbone", "epochs", "batch", "lr",
                             "weight_decay", "label_smoothing", "augment")},
        "img_size": f"{size[0]}x{size[1]}", "data_fraction": data_fraction,
        "best_epoch": best_epoch, "best_val_acc": round(float(best_acc), 4),
        "test_acc": round(float(test_acc), 4), "test_macro_f1": round(float(macro_f1), 4),
        **extra,
        "inference_ms_per_img": round(ms, 3),
        "params_M": round(sum(q.numel() for q in model.parameters()) / 1e6, 2),
        "train_minutes": round(train_min, 1), "run_dir": str(run_dir),
    }
    append_row(results_csv, row)
    print(json.dumps(row, indent=2))
    return row


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _bool(s: str) -> bool:
    return str(s).lower() in {"1", "true", "yes", "y"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help='folder with train/ valid/ test/ (e.g. "data/new plates")')
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--arch", default=DEFAULTS["arch"], choices=ARCHS)
    ap.add_argument("--pretrained", type=_bool, default=DEFAULTS["pretrained"])
    ap.add_argument("--freeze-backbone", type=_bool, default=DEFAULTS["freeze_backbone"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    ap.add_argument("--label-smoothing", type=float, default=DEFAULTS["label_smoothing"])
    ap.add_argument("--augment", default=DEFAULTS["augment"], choices=["none", "light", "strong", "realistic"])
    ap.add_argument("--img-h", type=int, default=DEFAULTS["img_h"])
    ap.add_argument("--img-w", type=int, default=DEFAULTS["img_w"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--out-dir", default="runs/classify")
    ap.add_argument("--results-csv", default="results/classifier_experiments.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-fraction", type=float, default=1.0, help="train on a fraction of train/ (quick tests)")
    ap.add_argument("--extra-test", help="second state dataset, one sub-folder per state (e.g. archive/data)")
    a = ap.parse_args()

    params = {k: getattr(a, k) for k in DEFAULTS}
    run_experiment(a.name, a.data, params, out_dir=a.out_dir, results_csv=a.results_csv,
                   workers=a.workers, data_fraction=a.data_fraction, extra_test=a.extra_test)


if __name__ == "__main__":
    main()
