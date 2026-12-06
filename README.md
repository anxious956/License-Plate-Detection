# License-Plate-Detection

Using computer vision to detect US license plates on vehicles. Built as an ECE 488 project.

## Quick start

```bash
pip install "us-plate-reader[ocr]"
plate-reader --state --ocr --source car.jpg  # or a folder of photos, a video file, or 0 for a webcam
plate-reader --help                          # every option
```

No PyTorch needed: the models run with onnxruntime and download on first use (detector 38 MB, state
classifier 45 MB). The whole install is about 270 MB, and a photo takes about 0.12 s on a laptop CPU
with detection, state and OCR. Annotated images
and a `detections.json` with every plate's box, confidence, state and text go to `results/demo/`.
Needs Python 3.10 or newer. Leave out `--state`, or `[ocr]` and `--ocr`, to skip those steps. The
package is `us-plate-reader` on PyPI; the command is `plate-reader` and the import `plate_reader`. The
latest code straight from GitHub:
`pip install "us-plate-reader[ocr] @ git+https://github.com/anxious956/License-Plate-Detection"`.

In Python:

```python
import cv2
from plate_reader import PlateOCR, load_classifier, load_detector, read_plates

detector, states, ocr = load_detector(), load_classifier(), PlateOCR()
for plate in read_plates(cv2.imread("car.jpg"), detector, classifier=states, ocr=ocr):
    print(plate["box"], plate["state"], plate["text"])   # plate["crop"] is the cropped plate image
    # plate["state"] is None when the classifier is unsure; plate["state_guess"] is its best answer anyway
```

| | Score | Measured on |
|---|---|---|
| Detector (YOLO26s) | mAP@50 0.913, mAP@50-95 0.685 | 400 held-out test images |
| Detector | finds 98.7% of plates (mAP@50 0.964) | 222 OpenALPR US photos from a different source |
| Detector + OCR | 86.5% of plates read exactly right | the same 222 OpenALPR US photos |
| Detector + state classifier (ResNet18) | 83.0% of states right (97.4% when the state name is readable); names one for 69% of plates and 95.9% of those are right, says "unsure" for the rest | 176 of the same photos, states read off the plates by hand |
| State classifier alone | 95.7% / 80.6% | clean plate photos: its own test set / a different dataset |

Trained on US plates only: plates from other countries are found less reliably, the OCR may misread
their formats, and the classifier only knows the 56 US states and territories.

## How it works

The system runs in two stages.

```
car photo ──► [1] YOLO plate detector ──► plate crop ──► [2] CNN state classifier ──► "TEXAS"
                                                     └──► fast-plate-ocr ────────────► "ABC1234"
```

| Stage | Task | Model | Dataset |
|---|---|---|---|
| 1 (main) | Find plates in an image (object detection) | YOLO26s (Ultralytics), COCO-pretrained, fine-tuned; YOLO11 n/s/m and YOLO26n compared | [Large License Plate Detection Dataset](https://www.kaggle.com/datasets/fareselmenshawii/large-license-plate-dataset): 25,500 / 1,000 / 400 images, YOLO labels |
| 2 | Which of 56 US states/territories issued the plate (classification) | ResNet / EfficientNet / MobileNet, ImageNet-pretrained | [gpiosenka/us-license-plates-image-classification](https://www.kaggle.com/datasets/gpiosenka/us-license-plates-image-classification): 8,161 train crops |
| Demo | Read the plate text | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct-s-v2-global-model`, pretrained on plates (not trained here); EasyOCR kept for comparison | – |

Each model also gets a **second test set from a different source** that it never trains on:

| Model | Extra test set | What it shows |
|---|---|---|
| Detector | [OpenALPR benchmark, US](https://github.com/openalpr/benchmarks/tree/master/endtoend/us): 222 US car photos | Does it find US plates in photos from another source? |
| State classifier | [tolgadincer/us-license-plates](https://www.kaggle.com/datasets/tolgadincer/us-license-plates): ~4,460 plate photos, 51 classes | Does it recognize states on plates outside its own dataset? |

## Run it on Google Colab

Open the notebooks in this order. Each one clones this repo, unzips its datasets, and saves runs
and results to Google Drive (`MyDrive/License-Plate-Detection/`), so a disconnect loses nothing.

Kaggle refuses dataset downloads from Colab's servers. So first download the zips on a PC
(`curl -L -o <owner>__<name>.zip https://www.kaggle.com/api/v1/datasets/download/<owner>/<name>`)
and upload them to `MyDrive/License-Plate-Detection/kaggle_zips/`:

- `fareselmenshawii__large-license-plate-dataset.zip`
- `gpiosenka__us-license-plates-image-classification.zip`
- `tolgadincer__us-license-plates.zip`

| Notebook | |
|---|---|
| [Overnight v2: both sweeps in one session](https://github.com/anxious956/License-Plate-Detection/blob/main/notebooks/overnight_v2.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/overnight_v2.ipynb) |
| [01 · Plate detector (YOLO11)](https://github.com/anxious956/License-Plate-Detection/blob/main/notebooks/01_plate_detector_yolo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/01_plate_detector_yolo.ipynb) |
| [02 · State classifier](https://github.com/anxious956/License-Plate-Detection/blob/main/notebooks/02_state_classifier.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/02_state_classifier.ipynb) |
| [03 · End-to-end demo](https://github.com/anxious956/License-Plate-Detection/blob/main/notebooks/03_pipeline_demo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/03_pipeline_demo.ipynb) |

Set **Runtime → Change runtime type → GPU** first.

## Hyperparameter tuning (the "additional work")

Each sweep changes one setting from a baseline at a time, so every chart compares a
single factor. All runs are scored on a held-out **test** split that training never sees.

- **Detector** ([configs/detector_sweep.yaml](https://github.com/anxious956/License-Plate-Detection/blob/main/configs/detector_sweep.yaml)):
  - Training-set size: 500 vs 5,000 vs 25,500 images.
  - Model size: n/s/m.
  - Input size: 416/640/832.
  - Learning rate, and SGD vs AdamW.
  - Augmentation: none/default/heavy.
  - Pretrained vs from scratch.
  - Each sweep run trains on the same 5,000-image subset to fit Colab time.
  - Metrics: mAP@50, mAP@50-95, precision, recall, OpenALPR US mAP, ms/image.
- **Classifier** ([configs/classifier_sweep.yaml](https://github.com/anxious956/License-Plate-Detection/blob/main/configs/classifier_sweep.yaml)):
  - Architecture, learning rate, batch size.
  - Augmentation, label smoothing.
  - Frozen backbone vs fine-tune vs from scratch.
  - Metrics: test accuracy, macro-F1, accuracy on the other state dataset, ms/image.
- Then a **final** run combines the best settings, uses all the training data, and trains longer.

`src/plot_results.py` turns the results CSVs into slide-ready charts (`results/figures/`)
and a summary table (`results/summary.md`).

## Naming the state on real photos

The state classifier first scored 98.9% on its own test set and 88.4% on a second dataset, but both
are clean, close-up plate photos. On plates our detector cuts out of real car photos it named only
**21%** of states right: those crops are small, blurry, at an angle, and dealer frames often hide the
state name. It answered "Rhode Island" for most of them.

`src/eval_states.py` measures this on the OpenALPR US photos. Their labels have no state, so
[results/openalpr_us_states.csv](https://github.com/anxious956/License-Plate-Detection/blob/main/results/openalpr_us_states.csv) adds one for 180 of the 222 photos,
read off each plate: `name` when the state name is readable, `design` when only the plate design
shows it (42 plates were too unclear to label).

The fix was a `realistic` augmentation in `src/train_classifier.py` that makes the clean training
photos look like detector crops: shrink and blur, JPEG artifacts, perspective, a random border (bumper,
frame), and a band hiding the top or bottom text. Same recipe otherwise (ResNet18, label smoothing 0.1):

| On plates cut from real car photos | Before (ResNet50) | After (ResNet18, realistic augmentation) |
|---|---|---|
| All 176 plates | 21.0% | **83.0%** |
| State name readable (76) | 44.7% | **97.4%** |
| Name hidden, design only (100) | 3.0% | **72.0%** |
| Right state in the top 3 | 24.4% | **93.8%** |
| Clean photos: own test set / other dataset | 98.9% / 88.4% | 95.7% / 80.6% |

It gives up a few points on clean photos for a large gain on real ones. Caveats: the test photos are
mostly Missouri (70), California (58) and Texas (20); the faded Missouri plates are the hardest
(46/70 right, 100/106 for all other states); and the augmentation was designed after looking at
these crops, although no test photo was used for training or for choosing the checkpoint.

Why Missouri: almost all of its test plates are the 2000s "bluebird" design, small "Missouri" script
at the top, a sticker in the middle (`AB1 C2D`) and often a St. Louis dealer frame. The training set's
149 Missouri photos are mostly clean collector plates, many of older designs. More real photos of that
design would fix it, but the 26,900-photo detector dataset (mostly outside the US) has only about 4. With
"state unsure" (below), 31 of the 36 Missouri plates it still names are right; the rest say unsure.

### "State unsure" instead of a wrong guess

The classifier always has a best answer, even for a plate with no state on it (a dealer or show
plate). So when its confidence is below 0.4, `read_plates` gives `state = None` and the command prints
"(state unsure)"; `state_guess` keeps the best answer and `--state-min-conf 0` turns this off.

| Threshold 0.4 | Names a state for | Right when it does | Right with no threshold |
|---|---|---|---|
| Real car photos (OpenALPR US, 176 plates) | 69% | **95.9%** | 83.0% |
| Second dataset (3,489 clean plate photos) | 75% | **94.7%** | 80.9% |
| Own test set (280) | 93% | **98.9%** | 95.7% |
| Plates a person could not name (41) | 44% | | |

The threshold was picked on the OpenALPR plates; the second dataset, never used to choose anything,
shows the same trade.

```bash
python src/eval_states.py --openalpr benchmarks/endtoend/us --classifiers models/state_classifier.pt
```

## Reading the plate text (OCR)

The OCR is used off the shelf, not trained here. `src/eval_ocr.py` scores the whole pipeline
(detect → crop → read) on the 222 OpenALPR US photos, which come labelled with their plate text:

| OCR | Plates read exactly right | Character error rate | ms/plate (CPU) |
|---|---|---|---|
| **fast-plate-ocr** `cct-s-v2-global-model` (default) | **192 / 222 (86.5%)** | 4.1% | 14 |
| EasyOCR, general-purpose (`--ocr-engine easyocr`) | 26 / 222 (11.7%) | 39.5% | 25 |

The detector finds 217 of the 222 plates. Most remaining OCR errors are look-alike characters
(0/O, 1/I, 8/B, W/M). fast-plate-ocr does not document its training data, so it may have seen some
of these photos; its own US validation score (94.6%) is higher than ours, which suggests it did not
memorise them. Results: [results/ocr_eval.csv](https://github.com/anxious956/License-Plate-Detection/blob/main/results/ocr_eval.csv).

```bash
git clone --depth 1 https://github.com/openalpr/benchmarks
python src/eval_ocr.py --detector models/plate_detector.pt --openalpr benchmarks/endtoend/us
```

## Literature review

[reports/License plate detection OCR literature.md](https://github.com/anxious956/License-Plate-Detection/blob/main/reports/License%20plate%20detection%20OCR%20literature.md)
covers about 25 sources on plate detection, plate OCR, ALPR datasets and leakage, and US state identification.
For each one it notes the problem, method, data, key results and what it means for this project. It also has a
table of published baselines to compare against and a linked reference list. The raw research notes are in
[research_notes/](https://github.com/anxious956/License-Plate-Detection/tree/main/research_notes).

## Repository layout

```
configs/    sweep definitions (YAML)
notebooks/  Colab notebooks 01-03
pyproject.toml               makes src/plate_reader installable (pip install .)
src/
  plate_reader/              the installable package: detect -> crop -> state -> OCR (CLI: plate-reader)
  pipeline.py                same as plate-reader, for running from a clone
  prepare_detection_data.py  YOLO / Pascal VOC / OpenALPR -> YOLO layout, training subsets
  train_detector.py          train + test-evaluate one YOLO run
  train_classifier.py        train + test-evaluate one state-classifier run
  tune.py                    run a sweep (resumable)
  plot_results.py            charts + summary.md
  eval_ocr.py                plate-reading accuracy of the whole pipeline on OpenALPR US
  eval_states.py             state accuracy on plates cut from real car photos (OpenALPR US)
  export_onnx.py             models/*.pt -> models/*.onnx (what the package runs), and a check that both agree
tests/      package tests (images, video, both OCR engines), run on Windows, macOS and Linux for every PR
results/    experiment CSVs, curves, figures (committed)
models/     final weights (small ones committed)
docs/       presentation outline
```

## Run locally (optional)

```bash
pip install -r requirements.txt   # everything, including training
pip install -e ".[ocr]"           # or just the package, editable
python src/prepare_detection_data.py --format yolo --src <large-license-plate-dataset folder> --out data/lp_5k --train-size 5000
python src/prepare_detection_data.py --format openalpr --src <benchmarks>/endtoend/us --out data/openalpr_us
python src/tune.py detector --data data/lp_5k/data.yaml --extra-test data/openalpr_us/data.yaml --list
python src/train_classifier.py --data "data/new plates" --name quick --epochs 2 --data-fraction 0.1
python src/pipeline.py --detector models/plate_detector.pt --ocr --source some_car.jpg
```

Datasets are **not** stored in this repo (see `.gitignore`). The notebooks download them.

## Runs without PyTorch (ONNX)

Since 1.2.0 the package runs both models with onnxruntime. They are the same trained networks,
exported by `src/export_onnx.py`, which also compares the two versions: on the 222 OpenALPR US photos
the boxes match (IoU 0.999) and all 243 plates get the same state.

| Laptop CPU (Intel i5-12500H), 10 photos, 17 plates | PyTorch (1.1) | ONNX (1.2) |
|---|---|---|
| Install size with `[ocr]` | ~1.5 GB | ~270 MB |
| Find plates | 171 ms/photo | ~85 ms/photo |
| Find + state + OCR | 546 ms/photo | ~120 ms/photo |

The default `onnxruntime` package runs on the CPU, which works on every computer. With an NVIDIA GPU,
install `onnxruntime-gpu` in its place and the package uses the GPU on its own. PyTorch checkpoints
still work, for example ones you trained yourself: `pip install "us-plate-reader[torch]"`, then pass
the `.pt` path to `load_detector` / `load_classifier` or `--detector` / `--classifier`.

Measured with the ONNX models (Ultralytics 8.4 NMS settings): 96.8% of plates found and 86.0% read
exactly on OpenALPR US (PyTorch with Ultralytics 8.3: 97.7% and 86.5%, one plate apart).

## Using the detector in another project

```python
from plate_reader import load_detector, read_plates
detector = load_detector()                         # ONNX; or load_detector("path/to/your_weights.pt")
for plate in read_plates(frame_bgr, detector):     # frame from cv2 / camera
    x1, y1, x2, y2 = plate["box"]
    crop = plate["crop"]                             # feed this to your OCR reader
```

The weights are cached in `~/.cache/plate_reader/` (set `PLATE_READER_CACHE` to change it). Inside a
clone of this repo `models/plate_detector.onnx` is used instead when it exists (`python src/export_onnx.py`
writes it).

## Responsible use

A license plate is personal data in many places (for example under the EU's GDPR and several US
state laws). Only process footage you are allowed to, and keep plate logs no longer than you need them.

## License

[GNU AGPL-3.0](https://github.com/anxious956/License-Plate-Detection/blob/main/LICENSE). The detector is built on Ultralytics YOLO, which is AGPL-3.0, and Ultralytics
applies that license to the models trained with it too. In short: you may use, change and share this
code and the weights, but if you ship them in a product or run them behind a web service, you must
publish your source code under the same license. For closed-source use, Ultralytics sells an
enterprise license.

## Credits

Datasets:
- Fares Elmenshawii, Large License Plate Detection Dataset (Kaggle, CC0). Its images come from
  Google Open Images, where each image carries its own license (mostly CC BY 2.0).
- gpiosenka, US license plates image classification (Kaggle).
- Tolga Dinçer, US License Plates (Kaggle, CC BY-SA 4.0). Used for testing only.
- OpenALPR benchmarks, US end-to-end set (GitHub, AGPL-3.0). Used for testing only, not redistributed here.

Detection framework: Ultralytics YOLO11 / YOLO26. OCR: fast-plate-ocr (ankandrew, MIT); EasyOCR for comparison.
