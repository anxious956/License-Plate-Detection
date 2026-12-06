"""Tests for the installed us-plate-reader package (run by .github/workflows/test.yml).

    pip install ".[ocr,test]" && pytest

Run them from a folder without models/ (CI does) to also test downloading the weights from the
GitHub release; from a clone they use the local models/ copy where there is one.
"""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest

import plate_reader

PLATE_BOX = (255, 300, 385, 365)  # where scene() draws the plate
PLATE_TEXT = "ABC1234"


def scene(text: str = PLATE_TEXT, state: str = "TEXAS"):
    """A plain drawing of a car's rear with a US-style plate: no photo, so nothing to license."""
    import cv2

    img = np.full((480, 640, 3), (90, 90, 95), np.uint8)
    cv2.rectangle(img, (120, 140), (520, 400), (160, 160, 165), -1)  # car rear
    cv2.rectangle(img, (150, 170), (490, 260), (40, 40, 45), -1)  # rear window
    cv2.rectangle(img, (130, 290), (200, 330), (30, 30, 200), -1)  # tail lights
    cv2.rectangle(img, (440, 290), (510, 330), (30, 30, 200), -1)
    x1, y1, x2, y2 = PLATE_BOX
    cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (20, 20, 20), -1)  # plate frame
    cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), -1)
    cv2.putText(img, state, (x1 + 38, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 60, 20), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + 9, y1 + 47), cv2.FONT_HERSHEY_DUPLEX, 0.8, (20, 20, 120), 2, cv2.LINE_AA)
    return img


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def run_cli(*args: str) -> subprocess.CompletedProcess:
    # the command installed next to this Python, not whichever plate-reader is first on PATH
    exe = shutil.which("plate-reader", path=sysconfig.get_path("scripts"))
    assert exe, "the plate-reader command was not installed"
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=600)


# ---- fast: no models needed ----

def test_version_matches_package_metadata():
    assert plate_reader.__version__ == importlib.metadata.version("us-plate-reader")


def test_import_stays_light():
    # training imports plate_reader in every data-loader worker: it must not pull in OpenCV or torch
    code = "import sys, plate_reader; print('cv2' in sys.modules or 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_public_names_are_listed_and_documented():
    for name in plate_reader.__all__:
        assert name in dir(plate_reader)
        assert getattr(plate_reader, name).__doc__, f"{name} has no docstring"


def test_cli_version_and_help():
    out = run_cli("--version")
    assert out.returncode == 0 and out.stdout.strip() == f"plate-reader {plate_reader.__version__}"
    out = run_cli("--help")
    assert out.returncode == 0
    for option in ("--source", "--state", "--state-min-conf", "--ocr", "--out", "--conf", "--save-crops"):
        assert option in out.stdout


def test_cli_rejects_missing_source(tmp_path):
    out = run_cli("--source", str(tmp_path / "nope.jpg"))
    assert out.returncode != 0 and "does not exist" in out.stderr


def test_damaged_download_is_refused(tmp_path, monkeypatch):
    from plate_reader import pipeline

    monkeypatch.chdir(tmp_path)  # no models/ here, so it has to download
    monkeypatch.setenv("PLATE_READER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(pipeline.urllib.request, "urlretrieve",
                        lambda url, dst: Path(dst).write_bytes(b"not a model"))
    with pytest.raises(RuntimeError, match="checksum"):
        pipeline.weights_path("detector")
    assert not any((tmp_path / "cache").iterdir()), "a damaged download was left in the cache"


# ---- end to end: downloads the models from the release once (65 MB) ----

@pytest.fixture(scope="module")
def models():
    from plate_reader import PlateOCR, load_classifier, load_detector

    return load_detector(), load_classifier(device="cpu"), PlateOCR()


def test_reads_a_plate(models):
    from plate_reader import read_plates

    detector, states, ocr = models
    plates = read_plates(scene(), detector, classifier=states, ocr=ocr)
    assert len(plates) == 1, plates
    p = plates[0]
    assert iou(p["box"], PLATE_BOX) > 0.5
    assert p["text"] == PLATE_TEXT
    assert p["state_guess"] in states.classes and 0 <= p["state_conf"] <= 1
    assert p["state"] in (p["state_guess"], None)  # None: not sure enough to name it


def test_runs_without_pytorch(tmp_path):
    # the whole pipeline with torch and ultralytics made impossible to import
    code = (
        "import sys; sys.modules['torch'] = sys.modules['ultralytics'] = None\n"
        "import cv2, plate_reader as pr\n"
        "img = cv2.imread(sys.argv[1])\n"
        "plates = pr.read_plates(img, pr.load_detector(), classifier=pr.load_classifier(), ocr=pr.PlateOCR())\n"
        "print(plates[0]['text'])\n"
    )
    import cv2

    cv2.imwrite(str(tmp_path / "car.png"), scene())
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "car.png")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == PLATE_TEXT


def test_pytorch_weights_agree_with_onnx(models):
    pytest.importorskip("ultralytics")  # only where us-plate-reader[torch] is installed (one CI job)
    from plate_reader import load_classifier, load_detector, read_plates

    detector, states, _ = models
    (onnx,) = read_plates(scene(), detector, classifier=states, state_min_conf=0)
    (pt,) = read_plates(scene(), load_detector("pt"), classifier=load_classifier("pt", device="cpu"),
                        state_min_conf=0)
    assert iou(onnx["box"], pt["box"]) > 0.95
    assert onnx["state"] == pt["state"] and abs(onnx["state_conf"] - pt["state_conf"]) < 0.01


def test_unsure_state(models):
    from plate_reader import read_plates

    detector, states, _ = models
    (sure,) = read_plates(scene(), detector, classifier=states, state_min_conf=0)
    assert sure["state"] == sure["state_guess"] and sure["state"] in states.classes
    (unsure,) = read_plates(scene(), detector, classifier=states, state_min_conf=1.01)
    assert unsure["state"] is None and unsure["state_guess"] == sure["state_guess"]
    assert unsure["state_conf"] == sure["state_conf"]


def test_empty_frame_has_no_plates(models):
    from plate_reader import read_plates

    assert read_plates(np.full((480, 640, 3), 128, np.uint8), models[0]) == []


def test_cli_end_to_end(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "car.png"), scene())
    out = run_cli("--state", "--ocr", "--save-crops", "--source", str(tmp_path / "car.png"),
                  "--out", str(tmp_path / "out"))
    assert out.returncode == 0, out.stderr
    found = json.loads((tmp_path / "out" / "detections.json").read_text())
    assert [d["text"] for d in found] == [PLATE_TEXT]
    assert (tmp_path / "out" / "car_annotated.jpg").exists()
    assert (tmp_path / "out" / "car_plate0.jpg").exists()


def test_cli_video(tmp_path):
    import cv2

    # 2 s of video, the car drifting right: the same path a webcam takes, minus the camera
    frames = 20
    video = cv2.VideoWriter(str(tmp_path / "car.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    assert video.isOpened(), "OpenCV cannot write mp4 here"
    for i in range(frames):
        video.write(np.roll(scene(), 2 * i, axis=1))
    video.release()

    out = run_cli("--ocr", "--source", str(tmp_path / "car.mp4"), "--out", str(tmp_path / "out"))
    assert out.returncode == 0, out.stderr
    found = json.loads((tmp_path / "out" / "detections.json").read_text())
    assert len({d["source"] for d in found}) == frames, "a plate was missed in some frames"
    read_right = sum(d["text"] == PLATE_TEXT for d in found)
    assert read_right >= 0.9 * frames, [d["text"] for d in found]  # video compression may blur a frame

    annotated = cv2.VideoCapture(str(tmp_path / "out" / "annotated.mp4"))
    assert annotated.isOpened(), "annotated.mp4 was not written"
    assert int(annotated.get(cv2.CAP_PROP_FRAME_COUNT)) == frames
    annotated.release()


def test_cli_rejects_unreadable_video(tmp_path):
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    out = run_cli("--source", str(tmp_path / "broken.mp4"), "--out", str(tmp_path / "out"))
    assert out.returncode != 0 and "could not open video" in out.stderr


# ---- EasyOCR, the old engine kept for comparison: only where it is installed (one CI job) ----

def test_easyocr_engine(models):
    pytest.importorskip("easyocr")
    from plate_reader import PlateOCR, read_plates

    (plate,) = read_plates(scene(), models[0])
    text, conf = PlateOCR("easyocr", gpu=False)(plate["crop"])
    # EasyOCR was never trained on plates (11.7% exact on real photos): only ask that it works
    assert text and text.isalnum() and text == text.upper()
    assert 0 <= conf <= 1
