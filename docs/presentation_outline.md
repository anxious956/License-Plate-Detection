# Presentation outline (10 minutes)

The requirements ask for these questions to be answered **explicitly**, so each one gets its own titled slide.
Fill in the `[ ]` numbers from `results/summary.md` after the Colab runs.

| # | Slide | Time | Content | Figure |
|---|---|---|---|---|
| 1 | Title | 0:15 | License plate detection, name, ECE 488 | – |
| 2 | **#1: What problem am I solving?** | 1:00 | Find plates in a car photo so they can be cropped and read (ALPR). Motivation: my OCR camera project needs clean plate crops. Second stage: identify the issuing state. | demo image with box |
| 3 | Datasets | 0:45 | Detector: Large License Plate Detection Dataset (25,500 / 1,000 / 400; sweep uses a 5k subset) + 222 OpenALPR US photos as a second test set. Classifier: 8,161 / 280 / 280 crops, 56 classes + ~4,460 plates from a second Kaggle dataset as a second test set. | `detector_dataset_samples.png`, `classifier_dataset_samples.png` |
| 4 | **#2: Model architecture** (detector) | 1:30 | YOLO11: CSP backbone → PAN neck → decoupled anchor-free head; one class; COCO-pretrained, fine-tuned. Loss: box (CIoU + DFL) + class (BCE). | architecture diagram |
| 5 | **#2: Model architecture** (classifier + pipeline) | 1:00 | Pretrained CNN with the 1000-class head swapped for a 56-class head. AdamW + one-cycle LR. Pipeline: detect → pad + crop → classify + EasyOCR. | pipeline diagram |
| 6 | **#3a: Language / tools / environment** | 0:30 | Python 3, PyTorch, torchvision, Ultralytics, OpenCV, EasyOCR, pandas/matplotlib. Google Colab GPU [T4/L4/A100]. GitHub repo. | logos |
| 7 | **#3b: Tuning (detector)** | 2:00 | One-factor-at-a-time: data size (500 / 5k / 25.5k), model size, image size, LR, optimizer, augmentation, pretrained vs scratch. Baseline mAP@50-95 [ ] → final [ ]. US photos mAP [ ]. | `detector_*.png`, `detector_speed_vs_accuracy.png` |
| 8 | **#3b: Tuning (classifier)** | 1:30 | Architecture, LR, batch, augmentation, label smoothing, transfer learning. Baseline acc [ ] → final [ ]. Accuracy on the other dataset [ ] (domain gap!). Most-confused states. | `classifier_*.png`, confusion matrix |
| 9 | Demo results | 0:45 | Annotated test images: box + state + OCR text. Failure cases (night, angle, tiny plates). | `results/demo/*` |
| 10 | Conclusion and next steps | 0:45 | What worked (pretraining, resolution, ...). Limitations (detection photos are worldwide, not only US; the clean state crops look different from real camera crops). Next: more US data, OCR fine-tuning, plug into the camera project. | – |

## Talking points to remember

- **Which parts are my own work** (requirement 1): reused Ultralytics, torchvision models and public datasets.
  My additions: data preparation (3 annotation formats, training subsets, second test sets), a resumable sweep framework, about 25 tuning runs
  across 2 models, test-set evaluation, the end-to-end pipeline and the analysis.
- Why **no horizontal flips** for the classifier: a mirrored plate has backwards text and is not a real plate.
- Why the optimizer is set explicitly in YOLO: with `optimizer=auto`, Ultralytics ignores `lr0`, so a learning-rate sweep would change nothing.
- Speed vs accuracy: matters for a live camera (ms/image column).
