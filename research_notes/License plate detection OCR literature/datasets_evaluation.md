# ALPR Datasets, Evaluation Protocols, and Cross-Dataset Generalization / Data Leakage

Context: these notes are for a course project that (1) trains a YOLO plate detector on the Kaggle "Large License Plate Detection Dataset" (fareselmenshawii) and also tests it on the OpenALPR benchmark US set, and (2) trains a US-state classifier on gpiosenka's Kaggle cropped-plate dataset and tests it on tolgadincer/us-license-plates. Research date: December 2026. All numbers come from the sources linked. Anything I could not check is listed under Gaps.

## Q1. Major ALPR datasets: size, region, annotations, splits

### Takeaway
Public ALPR benchmarks are small and regional. They are mostly Brazilian (SSIG-SegPlate, UFPR-ALPR, RodoSol-ALPR), Chinese/Taiwanese (CCPD, AOLP, ChineseLP), plus a few tiny US/EU sets (Caltech Cars, UCSD-Stills, OpenALPR-EU/US/BR). Our two detection sources sit at opposite ends. The Kaggle set is large, web-scraped, and multi-national. The OpenALPR US set is tiny (222 images), US-only, and one plate per text file.

### Cited Findings

**Large License Plate Detection Dataset (Kaggle, fareselmenshawii/large-license-plate-dataset)**
- Self-described as "one of the largest publicly available datasets for license plate detection". It was built by scraping Google Open Images and "integrates Roboflow datasets" — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset)
- Splits: 25,500 train, 1,000 val, 400 test. The page states a total of 27,900, but the splits sum to 26,900, so the page is internally inconsistent — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset)
- YOLO-format label files in train/val/test folders. About 2.54 GB. Listed license: CC0 Public Domain. Version 1, created and last updated 2023-09-27. Around 11.6k downloads and 22 notebooks at time of fetch — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset)
- The description also mentions "object confidence scores" in the labels, which is unusual for ground truth. Worth checking the actual label files — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset)

**Open Images (the upstream source of the Kaggle set)**
- License: "The annotations are licensed by Google LLC under CC BY 4.0 license". Images are listed as CC BY 2.0. Google makes "no representations or warranties regarding the license status of each image" — [Open Images V7 facts & figures](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- 600 boxable classes. Train has 14,610,229 boxes on 1,743,042 images. Val has 303,980 boxes on 41,620 images. Test has 937,327 boxes on 125,436 images — [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- Training boxes: about 90% were drawn manually with extreme clicking. About 10% were semi-automatic and human-verified at IoU > 0.7. Groups of more than 5 occluding instances get a single box with the "group-of" attribute. Val/test boxes were all drawn manually and cover all instances — [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)

**OpenALPR benchmarks (github.com/openalpr/benchmarks)**
- The repo describes itself as "Benchmark tests supporting the openalpr library" and is licensed AGPL-3.0. Top-level folders: detection, endtoend, moe-experiments, seg_and_ocr, speed — [GitHub repo](https://github.com/openalpr/benchmarks)
- `endtoend/` has subfolders br, eu, us, usimages — [GitHub endtoend](https://github.com/openalpr/benchmarks/tree/master/endtoend)
- File counts, checked via the GitHub contents API: us has 222 .jpg and 222 .txt; eu has 108 .jpg and 108 .txt; br has 115 images and 114 .txt (one image has no annotation file) — [GitHub API, endtoend/us](https://api.github.com/repos/openalpr/benchmarks/contents/endtoend/us)
- Annotation format: one tab-separated line per .txt file in the form `filename  x  y  width  height  plate_text`. Example from us: `0b86cecf-...jpg	935	362	99	49	YG9X2G`. Example from eu: `eu1.jpg	396	340	203	46	M5XSX`. Each file has a single plate box (top-left x, y, width, height in pixels) — [raw us annotation](https://raw.githubusercontent.com/openalpr/benchmarks/master/endtoend/us/0b86cecf-67d1-4fc0-87c9-b36b0ee228bb.txt)
- Laroca et al. describe OpenALPR-EU as 108 images used only for testing, calling it a "mini leave-one-dataset-out evaluation" — [Laroca et al., VISAPP 2022](https://ar5iv.labs.arxiv.org/html/2201.00267)

**CCPD (Xu et al., ECCV 2018, "Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline")**
- Chinese City Parking Dataset. The updated version has "over 300k images". CCPD-Base is split into train/val. The DB, Blur, FN, Rotate, Tilt and Challenge subsets are test sets. CCPD-Green (2020) adds 8-character new-energy plates. MIT license — [CCPD GitHub](https://github.com/detectRecog/CCPD)
- Annotations are encoded in the filename: area ratio, tilt, bbox, 4 vertices, plate characters, brightness, blurriness — [CCPD GitHub](https://github.com/detectRecog/CCPD)
- Protocol: one box per image, counted as correct if "IoU > 0.7". A plate read counts as correct only if all characters are correct — [CCPD GitHub](https://github.com/detectRecog/CCPD)
- Laroca et al. found 19.1% of CCPD test images (29,943 of about 157K) are near-duplicates of training images — [Laroca et al., IJCNN 2023](https://ar5iv.labs.arxiv.org/html/2304.04653)

**UFPR-ALPR (Laroca et al., IJCNN 2018, "A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector")**
- 4,500 images (1920×1080 PNG) of 150 vehicles. Both camera and vehicle move. Three cameras (GoPro Hero4 Silver, Huawei P9 Lite, iPhone 7 Plus), 1,500 images each. Split is 40% train, 40% test, 20% val. Per-image text annotations include the plate box, text, and each character's position. Access is for academic, non-commercial use under a license agreement — [UFPR VRI page](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/)

**RodoSol-ALPR (Laroca et al., VISAPP 2022)**
- 20,000 images (1280×720) from toll-plaza cameras on the ES-060 highway in Brazil. 5,000 images each of cars/motorcycles × Brazilian/Mercosur plates. Split is 8,000 train, 4,000 val, 8,000 test. Annotations give the four plate corners, text, vehicle type and layout. Academic-only license agreement — [RodoSol GitHub](https://github.com/raysonlaroca/rodosol-alpr-dataset)

**Other datasets (sizes as used in Laroca et al. VISAPP 2022)**
- Caltech Cars 126 (US), UCSD-Stills 291 (US), EnglishLP 509 (EU), OpenALPR-EU 108 (EU), ChineseLP 411 (CN), AOLP 2,049 (Taiwan), SSIG-SegPlate 2,000 (BR), UFPR-ALPR 4,500 (BR), RodoSol-ALPR 20,000 (BR) — [Laroca et al., VISAPP 2022](https://ar5iv.labs.arxiv.org/html/2201.00267)
- AOLP test sets: Protocol A has 683 test images and Protocol B has 611 — [Laroca et al., IJCNN 2023](https://ar5iv.labs.arxiv.org/html/2304.04653)

**State-classification datasets (Kaggle)**
- gpiosenka "US license plates - Image Classification": 56 classes (50 states, DC, 5 territories). 128×224×3 JPGs in which the plate fills at least 90% of the image. Has train/valid/test folders plus a CSV for custom splits. The author says duplicates were removed with a custom tool and that there is "no augmentation". CC0 license. Versions released 2023-07-16 to 2023-07-19. Image source is not stated — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/gpiosenka/us-license-plates-image-classification)
- tolgadincer "US License Plates": "US License Plates for 50 States + D.C." (51 classes). Images come from Wikipedia and plateshack.com. Includes historical plates going back to the early 1900s. Described as "relatively small" with high intra-class variability. CC BY-SA 4.0, about 3.15 GB, version 7 (2021-11-05) — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/tolgadincer/us-license-plates)

### Inferences
- The OpenALPR US set has one box per annotation file. Images with more than one visible plate would therefore count extra detections as false positives, which lowers precision and mAP on that set. Report recall at IoU ≥ 0.5 as well as mAP.
- The OpenALPR boxes are x,y,w,h in pixels, so they must be converted to YOLO-normalized cx,cy,w,h before running `model.val()`. Box tightness may differ from the Open Images convention, which affects mAP@50-95 more than mAP@50.
- The Kaggle detection dataset's CC0 label conflicts with the upstream licenses (Open Images annotations CC BY 4.0, images CC BY 2.0, plus unspecified Roboflow sources). The project should credit Open Images and not assume the images are public domain.
- State classifier: the label spaces differ (56 vs 51 classes). The 5 territories are absent from the tolgadincer set, so evaluation should cover only the 51 shared classes. The tolgadincer set has many old and rare plate designs from Wikipedia and plateshack, so expect a large domain shift. Both sets may share web sources such as Wikipedia images, which raises cross-dataset duplicate risk (not verified).

### Gaps
- Per-class counts for "Vehicle registration plate" in Open Images V7 were not on the facts page. I did not get them from the class-level CSVs.
- Which Roboflow datasets the Kaggle detection set merged, and whether its 400-image test set contains Roboflow images, is not documented on Kaggle.
- Image counts for the gpiosenka and tolgadincer datasets are not in the Kaggle metadata. Count them locally.
- I could not fetch the CCPD ECCV paper from CVF (HTTP 403), so the original-paper numbers (image count at release, resolution, RPnet AP/FPS) are unverified. I could not fetch primary sources for AOLP or SSIG-SegPlate either. Their sizes above come from Laroca et al.
- Caltech Cars primary page not fetched.

## Q2. Data leakage and near-duplicates

### Takeaway
Near-duplicates across train and test are common in popular plate datasets and inflate results. In AOLP, 47–68% of test images have a near-duplicate in training. Fixing the splits cuts recognition by 1–5 percentage points and can reorder model rankings. Roboflow-derived plate datasets have documented train/test contamination too, and our Kaggle detection set is partly Roboflow-derived.

### Cited Findings
- Citation: R. Laroca, V. Estevam, A. S. Britto Jr., R. Minetto, D. Menotti, "Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition," IJCNN 2023, arXiv:2304.04653, DOI 10.1109/IJCNN54540.2023.10191584 — [arXiv](https://arxiv.org/abs/2304.04653)
- Near-duplicates are defined as "different images of the same LP". They were found by comparing rectified plate crops with Euclidean distance in pixel space — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2304.04653)
- Test images with near-duplicates in training: AOLP-A 320/683 (46.9%), AOLP-B 413/611 (67.6%), CCPD 29,943/~157K (19.1%) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.04653)
- Six models were tested: CNNG, Holistic-CNN, Multi-Task, STAR-Net, TRBA, ViTSTR-Base. Drops from original to fair splits: AOLP up to 3.64 pp (Holistic-CNN, 96.75 → 93.11). CCPD up to 5.20 pp (STAR-Net, 78.53 → 73.33). CCPD mean went from 80.3% to 77.6% — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.04653)
- Rankings changed. On AOLP-B, CNNG went from best to third. On CCPD only 4th and 5th swapped — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.04653)
- The fair splits and duplicate lists are published at https://raysonlaroca.github.io/supp/lpr-train-on-test/ — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.04653)
- The Hugging Face card for morsetechlab/yolov11-license-plate-detection says its upstream Roboflow dataset ("License Plate Recognition Dataset", 10,125 images, roboflow-universe-projects/license-plate-recognition-rxg4e) "contains **train/test contamination** — the same source images appear in both the training and test splits", differing only by minor augmentation — [HF model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)
- That card reports YOLOv11x P 0.9893, R 0.9508, mAP@50 0.9813, mAP@50-95 0.7260, and notes these come from the contaminated split. Its planned fix is perceptual-hash deduplication, group-aware splits, and an external test set — [HF model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)
- Laroca et al. (VISAPP 2022) note that some small datasets produce many augmented images from one original, which causes pattern bias — [ar5iv 2201.00267](https://ar5iv.labs.arxiv.org/html/2201.00267)
- gpiosenka says duplicates were removed with a custom tool. The method is not described — [Kaggle](https://www.kaggle.com/api/v1/datasets/view/gpiosenka/us-license-plates-image-classification)

### Inferences
- The Kaggle detection set merges Roboflow datasets, and at least one popular Roboflow plate dataset has documented contamination. A high mAP on its own 400-image test split should therefore be treated as optimistic. The OpenALPR US set comes from an independent source and is the more trustworthy generalization number.
- A cheap project check: compute perceptual hashes (pHash/dHash) of train vs. val/test images and report the share of near-duplicates. Optionally re-evaluate on a deduplicated test subset. Run the same check between gpiosenka and tolgadincer.

### Gaps
- I found no published duplicate audit of the fareselmenshawii Kaggle dataset itself.
- I did not open HF Discussion #2 (the contamination examples).

## Q3. Cross-dataset generalization and dataset bias

### Takeaway
Plate datasets carry strong "signatures": a small CNN identifies the source dataset with about 95% accuracy. In a leave-one-dataset-out protocol, average recognition falls from 82.4% to 74.5%, and by up to 28 pp on single datasets such as AOLP. Detection holds up much better: YOLOv4 recall at IoU ≥ 0.5 goes only from 99.9% to 99.5%.

### Cited Findings
- Citation: R. Laroca, M. Santos, V. Estevam, E. Luz, D. Menotti, "A First Look at Dataset Bias in License Plate Recognition," SIBGRAPI 2022, arXiv:2208.10657 — [arXiv](https://arxiv.org/abs/2208.10657)
- The study uses eight datasets: RodoSol-ALPR, SSIG-SegPlate, UFOP, UFPR-ALPR (Brazil), and CCPD, ChineseLP, PKU, PlatesMania-CN (China). A lightweight classifier (DC-NET) predicts the source dataset with 95.2% accuracy for Brazil and 95.9% for China, against 25% chance — [ar5iv](https://ar5iv.labs.arxiv.org/html/2208.10657)
- The authors recommend cross-dataset evaluation, collecting from multiple web sources (single-source scraping still introduces bias), and accounting for camera type and compression as sources of bias — [ar5iv](https://ar5iv.labs.arxiv.org/html/2208.10657)
- Citation: R. Laroca et al., "On the Cross-dataset Generalization in License Plate Recognition," VISAPP 2022, pp. 166–178, doi:10.5220/0010846800003124, arXiv:2201.00267 — [RodoSol GitHub](https://github.com/raysonlaroca/rodosol-alpr-dataset); [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267)
- Setup: 12 OCR models, 9 datasets, traditional split vs. LODO. In LODO, one dataset's test set is held out and the model trains on all images from the others. Average recognition went from 82.4% (traditional) to 74.5% (LODO) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267)
- Per-dataset changes (traditional → LODO): AOLP 90.8 → 62.7 (−28.1), EnglishLP 80.4 → 63.6 (−16.8), RodoSol 50.8 → 41.8 (−9.0), UCSD-Stills 90.4 → 82.6 (−7.8), ChineseLP 91.5 → 85.5 (−6.0), UFPR-ALPR 68.7 → 63.3 (−5.4), SSIG 94.1 → 93.4, Caltech 90.0 → 89.5, OpenALPR-EU 85.1 → 88.3 (OpenALPR-EU had no training images in either setting) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267)
- Detection with YOLOv4 (672×416 input, correct if IoU ≥ 0.5): average recall 99.9% (traditional) vs. 99.5% (LODO). UFPR-ALPR was the lowest at 99.1% → 96.8% — [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267)

### Inferences
- For our detector, the literature suggests that plate *detection* transfers across datasets much better than *recognition*. A moderate drop from the Kaggle test set to OpenALPR US is plausible. A very large drop would point to annotation-convention mismatch or domain gaps (US-only plates, close-up vs. scene images) rather than "overfitting" alone.
- Testing the state classifier on tolgadincer is a true cross-dataset (LODO-style) evaluation. Bias research predicts a sizable accuracy drop, so the report should frame it as a generalization test, not a standard test-set score.
- The OpenALPR-EU convention ("test-only, never trained on") is exactly how we use OpenALPR US. Citing that convention justifies the protocol.

### Gaps
- I found no published cross-dataset numbers for detectors trained on Open Images plates and tested on OpenALPR US.
- I found no published results for state classification across Kaggle datasets.

## Q4. Evaluation metrics in ALPR

### Takeaway
ALPR papers usually score detection as a hit at IoU ≥ 0.5 (CCPD uses a stricter > 0.7). They score recognition as an exact match on all characters, and report end-to-end results as the share of plates both detected and read correctly. YOLO-style mAP@50 and mAP@50-95 are detector-benchmark metrics that ALPR papers rarely report.

### Cited Findings
- Detection is counted correct if IoU ≥ 0.5 with the ground truth (Laroca et al.) — [ar5iv 2201.00267](https://ar5iv.labs.arxiv.org/html/2201.00267)
- CCPD: one predicted box per image, correct if IoU > 0.7. AP is also reported — [CCPD GitHub](https://github.com/detectRecog/CCPD)
- Recognition: "A LP recognition is correct if and only if all characters in the LP number are correctly recognized" (CCPD). Laroca et al. likewise use the fraction of plates with all characters correct — [CCPD GitHub](https://github.com/detectRecog/CCPD); [ar5iv 2201.00267](https://ar5iv.labs.arxiv.org/html/2201.00267)
- The HF YOLOv11 plate model reports P, R, mAP@50 and mAP@50-95. The gap between its mAP@50 (0.98) and mAP@50-95 (0.73) shows how box tightness dominates the stricter metric for small objects like plates — [HF model card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)

### Inferences
- Report both mAP@50, which is comparable to ALPR's IoU ≥ 0.5 convention, and mAP@50-95, which is standard for YOLO. Add recall at IoU ≥ 0.5 on OpenALPR US to line up with Laroca et al.
- For the state classifier, report top-1 accuracy and macro-F1 or per-class accuracy, because the classes are imbalanced.

### Gaps
- I did not fetch the COCO and Ultralytics metric-definition pages this session. Standard definitions: mAP@50-95 averages AP over IoU thresholds 0.50:0.05:0.95. That definition should be cited from cocodataset.org or the Ultralytics docs before going into the final report.
