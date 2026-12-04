# License-Plate-Detection

Using computer vision to detect US license plates on vehicles. Built as an ECE 488 project.

The system runs in two stages. The plate crops it produces are the input for a separate OCR camera project.

```
car photo ──► [1] YOLO11 plate detector ──► plate crop ──► [2] CNN state classifier ──► "TEXAS"
                                                       └──► EasyOCR ──────────────────► "ABC1234"
```

| Stage | Task | Model | Dataset |
|---|---|---|---|
| 1 (main) | Find plates in an image (object detection) | YOLO11 (Ultralytics), COCO-pretrained, fine-tuned | [andrewmvd/car-plate-detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection): 433 images, VOC boxes |
| 2 | Which of 56 US states/territories issued the plate (classification) | ResNet / EfficientNet / MobileNet, ImageNet-pretrained | [gpiosenka/us-license-plates-image-classification](https://www.kaggle.com/datasets/gpiosenka/us-license-plates-image-classification): 8,161 train crops |
| Demo | Read the plate text | EasyOCR (off the shelf, not trained here) | – |

## Run it on Google Colab

Open the notebooks in this order. Each one clones this repo, downloads its dataset with
`kagglehub`, and saves runs and results to Google Drive (`MyDrive/License-Plate-Detection/`),
so a disconnect loses nothing.

| Notebook | |
|---|---|
| [01 · Plate detector (YOLO11)](notebooks/01_plate_detector_yolo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/01_plate_detector_yolo.ipynb) |
| [02 · State classifier](notebooks/02_state_classifier.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/02_state_classifier.ipynb) |
| [03 · End-to-end demo](notebooks/03_pipeline_demo.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anxious956/License-Plate-Detection/blob/main/notebooks/03_pipeline_demo.ipynb) |

Set **Runtime → Change runtime type → GPU** first.

## Hyperparameter tuning (the "additional work")

Each sweep changes one setting from a baseline at a time, so every chart compares a
single factor. All runs are scored on a held-out **test** split that training never sees.

- **Detector** ([configs/detector_sweep.yaml](configs/detector_sweep.yaml)): model size (n/s/m),
  input size (416/640/832), learning rate, SGD vs AdamW, augmentation (none/default/heavy),
  pretrained vs from scratch. Metrics: mAP@50, mAP@50-95, precision, recall, ms/image.
- **Classifier** ([configs/classifier_sweep.yaml](configs/classifier_sweep.yaml)): architecture,
  learning rate, batch size, augmentation, label smoothing, frozen backbone vs fine-tune vs
  from scratch. Metrics: test accuracy, macro-F1, ms/image.
- Then a **final** run combines the best settings and trains longer.

`src/plot_results.py` turns the results CSVs into slide-ready charts (`results/figures/`)
and a summary table (`results/summary.md`).

## Repository layout

```
configs/    sweep definitions (YAML)
notebooks/  Colab notebooks 01-03
src/
  prepare_detection_data.py  Pascal VOC -> YOLO format + train/val/test split
  train_detector.py          train + test-evaluate one YOLO run
  train_classifier.py        train + test-evaluate one state-classifier run
  tune.py                    run a sweep (resumable)
  plot_results.py            charts + summary.md
  pipeline.py                detect -> crop -> state -> OCR (images, video, webcam)
results/    experiment CSVs, curves, figures (committed)
models/     final weights (small ones committed)
docs/       presentation outline
```

## Run locally (optional)

```bash
pip install -r requirements.txt
python src/prepare_detection_data.py --src <downloaded car-plate-detection folder> --out data/plates_yolo
python src/tune.py detector --data data/plates_yolo/data.yaml --list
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

Datasets: andrewmvd (Kaggle, car-plate-detection) and gpiosenka (Kaggle, US license plates
image classification). Detection framework: Ultralytics YOLO11. OCR: EasyOCR.
