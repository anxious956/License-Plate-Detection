"""Car photo -> detect plate -> crop -> (state classifier) -> OCR.

`read_plates()` returns the box and crop of every plate in a frame, plus the state and text when a
classifier and OCR reader are given.

The models run with onnxruntime, so PyTorch is not needed. PyTorch checkpoints (.pt, from
train_detector.py / train_classifier.py) still work with `pip install "us-plate-reader[torch]"`.

Usage (after `pip install`, or `python src/pipeline.py` from a clone):
    plate-reader --source path/to/images_or_video          # detector weights download on first use
    plate-reader --ocr --source car.jpg                    # also read the plate text
    plate-reader --state --ocr --source ...                # also name the US state
    plate-reader --classifier my_classifier.pt --source ...  # a state classifier of your own
    plate-reader --ocr --ocr-engine easyocr --source ...   # old OCR, for comparison
    plate-reader --source 0                                # webcam
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# The trained models are attached to the GitHub release, so a pip install does not need a clone.
RELEASE = "https://github.com/anxious956/License-Plate-Detection/releases/download/v1.0.0/"
WEIGHTS = {  # name -> (file in a clone of the repo, approximate size, SHA-256 of the release copy)
    # ONNX (src/export_onnx.py): what the package uses
    "detector": (Path("models/plate_detector.onnx"), "38 MB", "52a7504e7a04681540101e90a82bfe47224cfa46478330bfe94b7ecc3c10c45b"),
    "classifier": (Path("models/state_classifier.onnx"), "45 MB", "a1c021eb93d4f4385b5c30f9423153c1ce4876f85fed9c391df48b64d3cd0bec"),
    # the PyTorch originals, for load_detector("pt") / load_classifier("pt")
    "detector_pt": (Path("models/plate_detector.pt"), "20 MB",
                    "6510225747c4fca34bb1e21560cc985cd806f43ef3f1857afe1a63757b883772"),
    "classifier_pt": (Path("models/state_classifier.pt"), "45 MB",
                      "477fbcb6953a7d65f626c227993ece798503519e38a5c4134a8c04e282273a88"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights_path(which: str, path: str | Path | None = None) -> Path:
    """Where a model's weights are: `path` if given, else the copy in models/ when run from a clone of
    the repo, else a copy downloaded once from the GitHub release into ~/.cache/plate_reader/.
    `which` is "detector" or "classifier" (ONNX), or "detector_pt" / "classifier_pt" (PyTorch)."""
    if path is not None:
        return Path(path)
    local, size, sha256 = WEIGHTS[which]
    if local.exists():
        return local
    cache = Path(os.environ.get("PLATE_READER_CACHE", Path.home() / ".cache" / "plate_reader"))
    target = cache / local.name
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = RELEASE + local.name
        print(f"Downloading the {which} ({size}) to {target} ...")
        tmp = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"could not download the {which} from {url} ({e}). Download it by hand "
                               f"and pass its path instead.") from e
        if _sha256(tmp) != sha256:  # a cut-off or altered download: never load it
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"the {which} downloaded from {url} is damaged (checksum mismatch). Run "
                               f"again to retry, or download it by hand and pass its path instead.")
        tmp.replace(target)
    return target


def detector_path(path: str | Path | None = None) -> Path:
    """Where the detector weights are (downloaded once if needed); same as weights_path("detector", path)."""
    return weights_path("detector", path)


def _torch_extra(what: str) -> ImportError:
    return ImportError(f"{what} needs PyTorch: pip install \"us-plate-reader[torch]\" "
                       f"(or use the ONNX model, the default)")


def _weights(which: str, path: str | Path | None) -> Path:
    if path == "pt":  # the released PyTorch weights instead of the ONNX ones
        return weights_path(f"{which}_pt")
    return weights_path(which, path)


def load_detector(path: str | Path | None = None):
    """The trained YOLO plate detector, ready for read_plates().

    Default: the ONNX model (no PyTorch needed). A .pt path (or "pt" for the released one) loads it
    with Ultralytics instead, which needs `pip install "us-plate-reader[torch]"`."""
    weights = _weights("detector", path)
    if weights.suffix == ".onnx":
        return OnnxDetector(weights)
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise _torch_extra(f"the PyTorch detector {weights}") from e
    return YOLO(str(weights))


def load_classifier(path: str | Path | None = None, device: str | None = None):
    """The trained US-state classifier, ready for read_plates(classifier=...).

    Default: the ONNX model. A .pt checkpoint from train_classifier.py (or "pt" for the released one)
    loads with PyTorch instead; `device` ("cpu", "cuda") only applies to that."""
    weights = _weights("classifier", path)
    if weights.suffix == ".onnx":
        return OnnxStateClassifier(weights)
    return StateClassifier(str(weights), device)


def _session(path: Path):
    import onnxruntime as ort

    # Uses an NVIDIA GPU when onnxruntime-gpu is installed instead of onnxruntime, else the CPU.
    opts = ort.SessionOptions()
    # Detector, classifier and OCR take turns on every plate. With spinning on, each session's idle
    # threads keep the CPU busy and slow the next one down (the full pipeline ran ~4x slower).
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = [p for p in ort.get_available_providers() if p != "AzureExecutionProvider"]
    return ort.InferenceSession(str(path), opts, providers=providers)


class OnnxDetector:
    """The YOLO plate detector run with onnxruntime: letterbox, model, then non-maximum suppression
    (what Ultralytics does around the same network). iou=0.5 is Ultralytics' predict default since 8.4;
    0.7 (the older default) keeps some loose second boxes around the same plate."""

    def __init__(self, path: str | Path, iou: float = 0.5):
        self.session = _session(Path(path))
        self.input = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map  # written by Ultralytics' export
        self.size = int(json.loads(meta.get("imgsz", "[640, 640]"))[0])  # 832 for ours: the training size
        self.stride = int(meta.get("stride", 32))
        self.iou = iou

    def detect(self, frame: np.ndarray, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """Boxes (x1, y1, x2, y2 in frame pixels) and confidences of the plates in one BGR frame."""
        h, w = frame.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = round(h * r), round(w * r)
        # pad only up to a multiple of the stride, centered (Ultralytics' LetterBox with auto=True)
        dh, dw = (self.size - nh) % self.stride / 2, (self.size - nw) % self.stride / 2
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else frame
        canvas = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        cx, cy, bw, bh, score = self.session.run(None, {self.input: x})[0][0]  # 5 x 8400 candidates
        keep = score >= conf
        cx, cy, bw, bh, score = cx[keep], cy[keep], bw[keep], bh[keep], score[keep]
        if not len(score):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        boxes = np.stack([cx - bw / 2 - left, cy - bh / 2 - top, cx + bw / 2 - left, cy + bh / 2 - top], 1) / r
        boxes = boxes.clip(0, [w, h, w, h]).astype(np.float32)
        xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), score.tolist(), conf, self.iou), int).reshape(-1)
        idx = idx[np.argsort(-score[idx])]
        return boxes[idx], score[idx].astype(np.float32)


def _classifier_input(crop_bgr: np.ndarray, h: int, w: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_AREA
                                  if crop_bgr.shape[1] > w else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


class OnnxStateClassifier:
    """The state classifier run with onnxruntime. Class names, input size and normalization come from
    the ONNX file's metadata (written by src/export_onnx.py)."""

    def __init__(self, path: str | Path):
        self.session = _session(Path(path))
        meta = {k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()
                if k in ("classes", "img_size", "mean", "std")}
        self.classes = meta["classes"]
        self.h, self.w = meta["img_size"]
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.input = self.session.get_inputs()[0].name

    def probs(self, crop_bgr: np.ndarray) -> list[float]:
        """Probability of every class (same order as self.classes)."""
        logits = self.session.run(None, {self.input: _classifier_input(crop_bgr, self.h, self.w,
                                                                        self.mean, self.std)})[0][0]
        e = np.exp(logits - logits.max())
        return (e / e.sum()).tolist()

    def __call__(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        prob = self.probs(crop_bgr)
        i = int(np.argmax(prob))
        return self.classes[i], float(prob[i])


class StateClassifier:
    """A PyTorch checkpoint written by train_classifier.py (needs `us-plate-reader[torch]`)."""

    def __init__(self, ckpt_path: str, device: str | None = None):
        try:
            import torch
            from .models import build_model
        except ImportError as e:
            raise _torch_extra(f"the PyTorch classifier {ckpt_path}") from e

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.classes = ck["classes"]
        self.h, self.w = ck["img_size"]
        self.mean = np.array(ck["mean"], dtype=np.float32)
        self.std = np.array(ck["std"], dtype=np.float32)
        self.model = build_model(ck["arch"], len(self.classes), pretrained=False, freeze_backbone=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    def probs(self, crop_bgr: np.ndarray) -> list[float]:
        """Probability of every class (same order as self.classes)."""
        x = self.torch.from_numpy(_classifier_input(crop_bgr, self.h, self.w, self.mean, self.std))
        x = x.to(self.device)
        with self.torch.no_grad():
            return self.model(x).softmax(1)[0].tolist()

    def __call__(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        prob = self.probs(crop_bgr)
        i = int(np.argmax(prob))
        return self.classes[i], float(prob[i])


OCR_ENGINES = ("fast", "easyocr")
FAST_OCR_MODEL = "cct-s-v2-global-model"


class PlateOCR:
    """Reads the text on a plate crop.

    engine="fast" (default): fast-plate-ocr, a small pretrained model made for license plates.
        On the 222 OpenALPR US photos the full pipeline reads 86.5% of plates exactly
        (src/eval_ocr.py, results/ocr_eval.csv).
    engine="easyocr": general-purpose EasyOCR, kept for comparison. It was never trained on plates
        and reads 11.7% of the same plates exactly.
    """

    def __init__(self, engine: str = "fast", model: str = FAST_OCR_MODEL, gpu: bool = True):
        if engine not in OCR_ENGINES:
            raise ValueError(f"unknown OCR engine {engine!r}, choose from {OCR_ENGINES}")
        self.engine = engine
        if engine == "fast":
            from fast_plate_ocr import LicensePlateRecognizer
            self.reader = LicensePlateRecognizer(model, device="auto")
        else:
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def __call__(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if self.engine == "fast":
            return self._read_fast(crop_bgr)
        return self._read_easyocr(crop_bgr)

    def _read_fast(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        pred = self.reader.run(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), return_confidence=True)[0]
        text = re.sub(r"[^A-Z0-9]", "", pred.plate.upper())
        # char_probs has one entry per slot (padding included): the plate is only as sure as its
        # least certain real character
        probs = pred.char_probs[:len(pred.plate)] if pred.char_probs is not None else []
        return text, float(np.min(probs)) if len(probs) else 0.0

    def _read_easyocr(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """EasyOCR restricted to plate characters. Keeps the tallest text line (the plate number,
        not the small state name / slogan)."""
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < 64:  # upscale tiny crops, OCR does much better
            s = 64 / gray.shape[0]
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        results = self.reader.readtext(gray, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        if not results:
            return "", 0.0
        def height(r):
            ys = [p[1] for p in r[0]]
            return max(ys) - min(ys)
        box, text, conf = max(results, key=height)
        return re.sub(r"[^A-Z0-9]", "", text.upper()), float(conf)


# Below this confidence the state is reported as unknown (None). Chosen on the OpenALPR US plates and
# checked on the second state dataset: there it answers 75% of plates and 94.7% of answers are right
# (80.9% when it always answers). A plate with no state on it (dealer, show or vanity plate) is the
# typical unsure case.
STATE_MIN_CONF = 0.4


def read_plates(frame: np.ndarray, detector, conf: float = 0.25, pad: float = 0.05,
                classifier: OnnxStateClassifier | StateClassifier | None = None, ocr: PlateOCR | None = None,
                state_min_conf: float = STATE_MIN_CONF) -> list[dict]:
    """Detect every plate in one BGR frame and return box, crop, and optional state/text.

    With a classifier, each plate gets "state" (None when the classifier is less sure than
    state_min_conf), "state_guess" (its best answer either way) and "state_conf". Pass
    state_min_conf=0 to always get a state."""
    h, w = frame.shape[:2]
    out = []
    if hasattr(detector, "detect"):  # OnnxDetector
        boxes, scores = detector.detect(frame, conf)
    else:  # an Ultralytics YOLO model
        result = detector.predict(frame, conf=conf, verbose=False)[0]
        boxes, scores = result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), score in zip(boxes, scores):
        px, py = (x2 - x1) * pad, (y2 - y1) * pad  # a little margin so edge characters are not cut
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        item = {"box": [x1, y1, x2, y2], "det_conf": round(float(score), 3), "crop": crop}
        if classifier is not None:
            guess, item["state_conf"] = classifier(crop)
            item["state"] = guess if item["state_conf"] >= state_min_conf else None
            item["state_guess"] = guess
        if ocr is not None:
            item["text"], item["ocr_conf"] = ocr(crop)
        out.append(item)
    return out


def draw(frame: np.ndarray, plates: list[dict]) -> np.ndarray:
    """A copy of the frame with a green box and a "TEXT STATE confidence" label on every plate
    returned by read_plates()."""
    img = frame.copy()
    for p in plates:
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        state = p.get("state") or ("state?" if "state_guess" in p else None)
        label = " ".join(filter(None, [p.get("text"), state, f"{p['det_conf']:.2f}"]))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), (0, 200, 0), -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img


def main() -> None:
    from . import __version__

    ap = argparse.ArgumentParser(prog="plate-reader", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--detector", help="detector weights, .onnx or .pt (.pt needs us-plate-reader[torch]); "
                    "default: models/plate_detector.onnx if it exists, else the release copy (downloaded once)")
    ap.add_argument("--state", action="store_true", help="name the US state (downloads the classifier once)")
    ap.add_argument("--classifier", help="a state classifier of your own, .onnx or .pt (implies --state)")
    ap.add_argument("--state-min-conf", type=float, default=STATE_MIN_CONF,
                    help="report the state as unknown when the classifier is less sure than this (0-1); "
                    f"0 = always name one; default: {STATE_MIN_CONF}")
    ap.add_argument("--ocr", action="store_true", help="read the plate text")
    ap.add_argument("--ocr-engine", choices=OCR_ENGINES, default="fast",
                    help="fast = fast-plate-ocr, trained on plates (default); easyocr = general-purpose EasyOCR")
    ap.add_argument("--ocr-model", default=FAST_OCR_MODEL, help="fast-plate-ocr model name")
    ap.add_argument("--source", required=True, help="image, folder of images, video file, or webcam index")
    ap.add_argument("--out", default="results/demo", type=Path,
                    help="folder for the annotated images (or annotated.mp4) and detections.json; "
                    "default: results/demo")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="lowest detector confidence (0-1) to count as a plate; lower finds more plates "
                    "but also more false ones; default: 0.25")
    ap.add_argument("--save-crops", action="store_true",
                    help="also save every cropped plate as its own image in --out")
    a = ap.parse_args()
    if not a.source.isdigit() and not Path(a.source).exists():
        ap.error(f"--source {a.source} does not exist: give an image, a folder of images, a video file, "
                 "or a webcam index such as 0")
    if a.detector and not Path(a.detector).exists():
        ap.error(f"--detector {a.detector} does not exist")

    detector = load_detector(a.detector)
    classifier = load_classifier(a.classifier) if (a.state or a.classifier) else None
    ocr = PlateOCR(a.ocr_engine, a.ocr_model) if a.ocr else None
    a.out.mkdir(parents=True, exist_ok=True)
    log = []

    def handle(frame, tag):
        plates = read_plates(frame, detector, a.conf, classifier=classifier, ocr=ocr,
                             state_min_conf=a.state_min_conf)
        for i, p in enumerate(plates):
            if a.save_crops:
                cv2.imwrite(str(a.out / f"{tag}_plate{i}.jpg"), p["crop"])
            log.append({"source": tag, **{k: v for k, v in p.items() if k != "crop"}})
        return draw(frame, plates), plates

    src = Path(a.source)
    if a.source.isdigit() or src.suffix.lower() in VID_EXTS:
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
        if not cap.isOpened():
            ap.error(f"could not open {'webcam' if a.source.isdigit() else 'video'} {a.source}")
        writer, n = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis, _ = handle(frame, f"frame{n:06d}")
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(str(a.out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            n += 1
        cap.release()
        if writer:
            writer.release()
    else:
        files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            vis, plates = handle(frame, f.stem)
            cv2.imwrite(str(a.out / f"{f.stem}_annotated.jpg"), vis)
            summary = ", ".join(" ".join(filter(None, [
                p.get("text"), p.get("state") or ("(state unsure)" if "state_guess" in p else None)])) or "plate"
                for p in plates) or "no plate"
            print(f"{f.name}: {summary}")

    (a.out / "detections.json").write_text(json.dumps(log, indent=2))
    print(f"Saved annotated output + detections.json to {a.out}")


if __name__ == "__main__":
    main()
