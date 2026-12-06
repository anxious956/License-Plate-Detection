# License-Plate-Detection

Using computer vision to detect US license plates on vehicles. Built as an ECE 488 project.

The system runs in two stages. The plate crops it produces are the input for a separate OCR camera project.

```
car photo ──► [1] YOLO plate detector ──► plate crop ──► [2] CNN state classifier ──► "TEXAS"
                                                     └──► fast-plate-ocr ────────────► "ABC1234"
```

| Stage | Task | Model | Dataset |
|---|---|---|---|
| 1 (main) | Find plates in an image (object detection) | YOLO11 (Ultralytics), COCO-pretrained, fine-tuned | [Large License Plate Detection Dataset](https://www.kaggle.com/datasets/fareselmenshawii/large-license-plate-dataset): 25,500 / 1,000 / 400 images, YOLO labels |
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
| [Overnight v2: both sweeps in one session](notebooks/overnight_v2.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/overnight_v2.ipynb) |
| [01 · Plate detector (YOLO11)](notebooks/01_plate_detector_yolo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/01_plate_detector_yolo.ipynb) |
| [02 · State classifier](notebooks/02_state_classifier.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/02_state_classifier.ipynb) |
| [03 · End-to-end demo](notebooks/03_pipeline_demo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/03_pipeline_demo.ipynb) |

Set **Runtime → Change runtime type → GPU** first.

## Hyperparameter tuning (the "additional work")

Each sweep changes one setting from a baseline at a time, so every chart compares a
single factor. All runs are scored on a held-out **test** split that training never sees.

- **Detector** ([configs/detector_sweep.yaml](configs/detector_sweep.yaml)):
  - Training-set size: 500 vs 5,000 vs 25,500 images.
  - Model size: n/s/m.
  - Input size: 416/640/832.
  - Learning rate, and SGD vs AdamW.
  - Augmentation: none/default/heavy.
  - Pretrained vs from scratch.
  - Each sweep run trains on the same 5,000-image subset to fit Colab time.
  - Metrics: mAP@50, mAP@50-95, precision, recall, OpenALPR US mAP, ms/image.
- **Classifier** ([configs/classifier_sweep.yaml](configs/classifier_sweep.yaml)):
  - Architecture, learning rate, batch size.
  - Augmentation, label smoothing.
  - Frozen backbone vs fine-tune vs from scratch.
  - Metrics: test accuracy, macro-F1, accuracy on the other state dataset, ms/image.
- Then a **final** run combines the best settings, uses all the training data, and trains longer.

`src/plot_results.py` turns the results CSVs into slide-ready charts (`results/figures/`)
and a summary table (`results/summary.md`).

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
memorise them. Results: [results/ocr_eval.csv](results/ocr_eval.csv).

```bash
git clone --depth 1 https://github.com/openalpr/benchmarks
python src/eval_ocr.py --detector models/plate_detector.pt --openalpr benchmarks/endtoend/us
```

## Literature review

[reports/License plate detection OCR literature.md](reports/License%20plate%20detection%20OCR%20literature.md)
covers about 25 sources on plate detection, plate OCR, ALPR datasets and leakage, and US state identification.
For each one it notes the problem, method, data, key results and what it means for this project. It also has a
table of published baselines to compare against and a linked reference list. The raw research notes are in
[research_notes/](research_notes/).

## Repository layout

```
configs/    sweep definitions (YAML)
notebooks/  Colab notebooks 01-03
src/
  prepare_detection_data.py  YOLO / Pascal VOC / OpenALPR -> YOLO layout, training subsets
  train_detector.py          train + test-evaluate one YOLO run
  train_classifier.py        train + test-evaluate one state-classifier run
  tune.py                    run a sweep (resumable)
  plot_results.py            charts + summary.md
  pipeline.py                detect -> crop -> state -> OCR (images, video, webcam)
  eval_ocr.py                plate-reading accuracy of the whole pipeline on OpenALPR US
results/    experiment CSVs, curves, figures (committed)
models/     final weights (small ones committed)
docs/       presentation outline
```

## Run locally (optional)

```bash
pip install -r requirements.txt
python src/prepare_detection_data.py --format yolo --src <large-license-plate-dataset folder> --out data/lp_5k --train-size 5000
python src/prepare_detection_data.py --format openalpr --src <benchmarks>/endtoend/us --out data/openalpr_us
python src/tune.py detector --data data/lp_5k/data.yaml --extra-test data/openalpr_us/data.yaml --list
python src/train_classifier.py --data "data/new plates" --name quick --epochs 2 --data-fraction 0.1
python src/pipeline.py --detector models/plate_detector.pt --ocr --source some_car.jpg
```

Datasets are **not** stored in this repo (see `.gitignore`). The notebooks download them.

## Using the detector in another project

```python
from ultralytics import YOLO
from src.pipeline import read_plates
detector = YOLO("models/plate_detector.pt")
for plate in read_plates(frame_bgr, detector):     # frame from cv2 / camera
    x1, y1, x2, y2 = plate["box"]
    crop = plate["crop"]                             # feed this to your OCR reader
```

## Credits

Datasets:
- Fares Elmenshawii, Large License Plate Detection Dataset (Kaggle, CC0). Its images come from
  Google Open Images, where each image carries its own license (mostly CC BY 2.0).
- gpiosenka, US license plates image classification (Kaggle).
- Tolga Dinçer, US License Plates (Kaggle, CC BY-SA 4.0). Used for testing only.
- OpenALPR benchmarks, US end-to-end set (GitHub, AGPL-3.0). Used for testing only, not redistributed here.

Detection framework: Ultralytics YOLO11 / YOLO26. OCR: fast-plate-ocr (ankandrew, MIT); EasyOCR for comparison.
