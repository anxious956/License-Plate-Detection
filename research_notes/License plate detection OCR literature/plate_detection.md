# License Plate Detection (Localization) with Deep Learning: YOLO-based Approaches

Scope: per-paper notes for an ECE 488 project that fine-tunes Ultralytics YOLO11 and YOLO26 for single-class plate detection. The model is trained on the Kaggle "Large License Plate Detection Dataset" (~25.5k Open Images photos) and tested additionally on 222 US OpenALPR benchmark images.

Reading status. Several primary PDFs could not be read in full, because the fetch tool returns raw PDF bytes and no PDF text extractor was available. These were affected: Laroca 2018 (full PDF), Silva & Jung ECCV 2018 (CVF page blocked with 403; only the abstract via ECVA), the Shashirangana survey (403), and CEUR Vol-4004 paper6. Each such item is marked [abstract only] or [not read].

---

## Q1. Laroca et al. 2018, "A Robust Real-Time ALPR Based on the YOLO Detector" (IJCNN 2018)

### Takeaway
This early YOLO-based ALPR paper introduced the UFPR-ALPR dataset: 4,500 frames from moving cameras. It showed that a CNN/YOLO cascade can beat commercial systems on end-to-end recognition. The abstract reports only end-to-end recognition, with no plate-detection metric. [abstract only]

### Cited Findings
- **Citation:** R. Laroca, E. Severo, L. A. Zanlorensi, L. S. Oliveira, G. R. Gonçalves, W. R. Schwartz, D. Menotti. "A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector." IJCNN 2018. DOI 10.1109/IJCNN.2018.8489629. arXiv:1802.09567 — [arXiv](https://arxiv.org/abs/1802.09567)
- **Problem:** ALPR "in the wild," with both the camera and the vehicles moving. Vehicle types include cars, motorcycles, buses and trucks — [arXiv](https://arxiv.org/abs/1802.09567)
- **Method (abstract-level):** CNNs are trained and fine-tuned for each ALPR stage. Character segmentation and recognition use a two-stage approach, with inverted plates and flipped characters used as augmentation — [arXiv](https://arxiv.org/abs/1802.09567)
- **Dataset:** UFPR-ALPR, 150 videos / 4,500 frames — [arXiv](https://arxiv.org/abs/1802.09567). The companion 2021 paper gives the resolution as 1920×1080 — [arXiv HTML 1909.01754v4](https://arxiv.org/html/1909.01754v4)
- **Results (end-to-end recognition rate):**
  - On SSIG (2,000 frames, 101 vehicle videos): 93.53% at 47 FPS. Sighthound scored 89.80%, OpenALPR 93.03% and prior work 81.80%.
  - On UFPR-ALPR: 78.33% at 35 FPS. Commercial trial versions scored below 70%.
  - Source: [arXiv](https://arxiv.org/abs/1802.09567)
- **Limitations:** The abstract reports no separate plate-detection precision, recall or mAP. The data is Brazilian plates only.

### Inferences
- **What it means for our project:**
  - We can cite UFPR-ALPR as the classic "hard" benchmark. Its 78.33% end-to-end rate shows how much harder moving-camera, high-resolution scenes are than fixed-camera ones.
  - The paper detects the vehicle before the plate. Our single-stage, plate-only detector on full images is a simpler design choice and should be justified against this cascade (see Q2 for the reason the cascade exists).

### Gaps
- Exact detector variants, input sizes and plate-detection recall come from the full PDF, which was not readable here. The 2021 paper (Q2) supersedes them.

---

## Q2. Laroca et al. 2021, "An Efficient and Layout-Independent ALPR System Based on the YOLO Detector" (IET ITS)

### Takeaway
A two-stage cascade (vehicle detection, then plate detection) built on YOLOv2 and Fast-YOLOv2 reaches 99.45% average plate-detection recall at IoU > 0.5 across eight public datasets. The authors justify the cascade explicitly: plates are small and easily confused with other text in the scene.

### Cited Findings
- **Citation:** R. Laroca, L. A. Zanlorensi, G. R. Gonçalves, E. Todt, W. R. Schwartz, D. Menotti. IET Intelligent Transport Systems 15(4):483–503, 2021. DOI 10.1049/itr2.12030. arXiv:1909.01754 — [arXiv](https://arxiv.org/abs/1909.01754)
- **Vehicle detector:** a modified YOLOv2. Input is 448×288 instead of 416×416, about 25% fewer pixels, with k-means anchors and 2 classes (car, motorcycle) — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Plate detector and layout classifier:** a modified Fast-YOLOv2 with 5 layout classes, costing 5.53 BFLOP. For comparison, YOLOv2 costs 29.35 and YOLOv3 66.32 — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Recognition:** CR-NET with input 352×128 and 35 classes — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Why detect the vehicle first:**
  - Traffic scenes contain many text blocks, such as traffic signs and storefront phone numbers, that can be mistaken for plates.
  - "LPs often occupy very small regions" and detectors struggle with small objects.
  - The authors say the vehicle stage reduces both false positives and false negatives (their Fig. 10).
  - Source: [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Datasets:**

  | Dataset | Images | Resolution |
  |---|---|---|
  | Caltech Cars | 126 | 896×592 |
  | EnglishLP | 509 | 640×480 |
  | UCSD-Stills | 291 | 640×480 |
  | ChineseLP | 411 | various |
  | AOLP | 2,049 | various |
  | OpenALPR-EU | 108 | various |
  | SSIG-SegPlate | 2,000 | 1920×1080 |
  | UFPR-ALPR | 4,500 | 1920×1080 |

  The authors released 38,351 bounding boxes they labeled on 6,239 images — [arXiv HTML](https://arxiv.org/html/1909.01754v4); [arXiv abs](https://arxiv.org/abs/1909.01754)
- **Plate-detection recall (IoU > 0.5):**

  | Dataset | Recall (%) |
  |---|---|
  | Caltech Cars | 99.13 ± 1.19 |
  | EnglishLP | 100.00 ± 0.00 |
  | UCSD-Stills | 100.00 ± 0.00 |
  | ChineseLP | 99.63 ± 0.34 |
  | AOLP | 99.85 ± 0.10 |
  | OpenALPR-EU | 98.52 ± 0.51 |
  | SSIG-SegPlate | 99.80 ± 0.24 |
  | UFPR-ALPR | 98.67 ± 0.25 |
  | **Average** | **99.45 ± 0.33** |

  Excluding vehicles already missed at stage 1, the average is 99.51 ± 0.29 — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Vehicle detection:** average precision 98.37 ± 0.65%, recall 99.92 ± 0.08% — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **End-to-end recognition:** 96.9 ± 1.0% average. The lowest score is UFPR-ALPR at 90.0 ± 0.7%, and OpenALPR-EU reaches 97.8 ± 0.5% — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Speed:** more than 70 FPS on an NVIDIA Titan Xp, down from 28 ms to 14 ms versus the authors' earlier system — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- **Limitations:**
  - It is a two-network cascade, so plate recall is capped by vehicle recall.
  - The metric is recall at IoU > 0.5, not mAP50-95, so it is not directly comparable with Ultralytics metrics.
  - The authors tested several input sizes, but the portion read gave no quantitative accuracy-versus-resolution analysis.

### Inferences
- **What it means for our project:**
  - 99.45% recall at IoU 0.5 is a strong reference point for "plate detection is nearly solved on curated datasets." Our mAP50 or recall at IoU 0.5 on OpenALPR-US can be compared to it loosely. Note the difference in protocol: theirs is a cascade, ours detects on full images in one stage.
  - The paper does not cover US images; the closest US-like datasets in it are Caltech Cars and UCSD-Stills, both 640-896 px wide. Our 222 OpenALPR-US photos are similar in spirit, so near-ceiling recall is plausible there.
  - The authors' small-object and false-positive argument tells us what to look at in error analysis: false positives on signs or text, and misses on small or distant plates. It is also a motivation to try larger `imgsz` or tiling.

### Gaps
- The second half of the paper (offset > 100k characters) was not read; it may contain cross-dataset or leave-one-dataset-out experiments.
- The portion read does not say whether the networks were initialized from pretrained weights.

---

## Q3. Silva & Jung 2018, "License Plate Detection and Recognition in Unconstrained Scenarios" (ECCV 2018, WPOD-Net)

### Takeaway
WPOD-Net detects plates under oblique views and rectifies them by regressing affine parameters, so it outputs a quadrilateral rather than an axis-aligned box. It runs after a vehicle detector. [abstract only, plus secondary descriptions]

### Cited Findings
- **Citation:** S. Montazzolli Silva, C. Rosito Jung. "License Plate Detection and Recognition in Unconstrained Scenarios." ECCV 2018, pp. 580–596 — [ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php)
- **Problem:** in unconstrained captures, oblique views heavily distort plates — [ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php)
- **Method:** a CNN detects and rectifies several distorted plates in one image, and the rectified crops go to OCR. The authors also released manual annotations for a challenging multi-region set — [ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php)
- **Output encoding:** WPOD-Net encodes each plate's location as six affine-transformation parameters — [arXiv 2509.06246 (secondary)](https://arxiv.org/pdf/2509.06246). Its forward pass yields an 8-channel map: object probabilities plus affine parameters — [arXiv 2311.16179 (secondary)](https://arxiv.org/pdf/2311.16179)
- **Results:** without adaptation or fine-tuning, it performs on par with state-of-the-art commercial systems on traditional datasets and outperforms academic and commercial systems on challenging ones — [ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php)
- **Code:** in the official repository, vehicle detection and OCR run on Darknet. The example detector training uses Adam, learning rate 0.001, 300,000 iterations and batch size 64 — [GitHub](https://github.com/sergiomsilva/alpr-unconstrained)
- **Follow-up work:** a Sobel-edge-augmented WPOD variant is evaluated with quadrilateral IoU — [arXiv 2212.07066](https://arxiv.org/pdf/2212.07066)

### Inferences
- **What it means for our project:**
  - Our detector outputs axis-aligned boxes. On oblique plates, the box contains background and the plate is skewed, which hurts OCR. WPOD-Net is the standard citation for "rectification helps."
  - A possible extension, out of scope unless time allows: Ultralytics OBB (oriented boxes) or a keypoint/pose head for plate corners, followed by a perspective warp.
  - Our Open Images training data has axis-aligned boxes only, so quadrilateral supervision is not available without relabeling.

### Gaps
- No quantitative numbers were extracted. CD-HARD results, WPOD-Net input resolution and thresholds, and per-dataset accuracies need the full paper; the CVF page returned 403 and the PDF could not be parsed. I recall CD-HARD being about 102 hard images from the Cars Dataset, but this is unverified and should not be cited without checking.

---

## Q4. ALPR surveys: taxonomy

### Takeaway
Surveys split ALPR into plate detection/localization, (optional) character segmentation, and character recognition. Deep-learning-era surveys then classify methods as multi-stage (cascaded) or single-stage/end-to-end. Our project sits entirely inside the detection stage.

### Cited Findings
- **Shashirangana et al.,** "Automated License Plate Recognition: A Survey on Methods and Techniques," IEEE Access. The listing dates it 2021; the brief cited 2020, so verify the year. It targets deep-learning researchers and organizes work into multi-stage and single-stage plate recognition — [Cardiff ORCA PDF](https://orca.cardiff.ac.uk/id/eprint/147059/1/Automated_License_Plate_Recognition_A_Survey_on_Methods_and_Techniques.pdf) [not read in full; description from search snippet]
- **Khan et al.,** IEEE Access, Jan 2023: reviews only neural-network ALPR methods for detection, extraction and recognition. It groups work by network type (CNN, residual, recurrent, LSTM) and covers fog, motion blur and synthetic data — [DOAJ](https://www.doaj.org/article/462ebfc1c852495ba7c59067b4b28465) [snippet only]
- **Ismail et al.,** "ALPR in In-the-Wild Scenarios: A Comprehensive Review, Open Issues, and Future Directions," IEEE Access, listing dated 2025. It covers detection, rectification and recognition under uncontrolled conditions, plus benchmark datasets — [record](https://library.kab.ac.ug/Record/doaj-art-a76b387e23464cf5a18c94aa3099fa2a/Description) [snippet only]
- **Mufti & Shah,** Sensors 21(9):3028, 2021: a classical pipeline survey covering extraction, character segmentation and character recognition — [MDPI](https://mdpi.com/1424-8220/21/9/3028)
- **Example of a multi-stage cascade:** Laroca 2021 detects vehicle, then plate plus layout, then recognizes characters (Q2) — [arXiv HTML](https://arxiv.org/html/1909.01754v4)

### Inferences
- A suggested taxonomy for our report:
  - **Detection:** two-stage region-proposal detectors versus one-stage detectors (YOLO/SSD), and plate-only versus vehicle-then-plate cascades.
  - **Segmentation:** explicit character segmentation versus segmentation-free recognition.
  - **Recognition:** per-character CNN, sequence models (CRNN/CTC), or end-to-end detection plus recognition.
- **What it means for our project:** we are a single-stage, plate-only, one-class detector. This is the simplest point in the taxonomy, so the report should state that recognition and OCR are out of scope or handled separately.

### Gaps
- None of the survey texts were read in full; the taxonomy descriptions come from abstracts and snippets. No 2024 or 2026 ALPR survey was confirmed in the searches.

---

## Q5. Small-object issues and input resolution

### Takeaway
Plates are small relative to street or car photos. This is the main stated reason for cascades (Laroca 2021) and for YOLO26's STAL label assignment. Quantitative ALPR evidence on how image size affects accuracy was not found in the sources read.

### Cited Findings
- "LPs often occupy very small regions," and detectors struggle with small objects. This is why Laroca et al. detect vehicles first — [arXiv HTML 1909.01754v4](https://arxiv.org/html/1909.01754v4)
- Laroca et al. tested several input sizes (448×288 to 832×576 for vehicles; 256×96 and 384×128 for CR-NET) to trade speed against accuracy. The portion read gave no accuracy-versus-resolution table — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- The official YOLO26 paper says prior YOLO detectors "can leave the smallest objects without positive label assignments." STAL is designed to guarantee positive coverage for small objects — [arXiv 2606.03748](https://arxiv.org/abs/2606.03748)
- Ultralytics docs: STAL "improves positive label coverage for small objects" — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- The Sapkota et al. YOLO26 paper gives no size threshold for STAL — [arXiv HTML 2509.25164v5](https://arxiv.org/html/2509.25164v5)
- The YOLOv8 plate paper below trained and tested only at 640 px — [arXiv 2512.16826](https://arxiv.org/html/2512.16826v1)

### Inferences
- High-resolution sources such as UFPR-ALPR and SSIG (1920×1080) shrink plates to a few pixels at 640 px input. That favors either a cascade, a higher `imgsz` (960/1280), or tiling (e.g., SAHI-style slicing).
- **What it means for our project:**
  - Report the plate-size distribution of our test sets (box area as a fraction of the image) and break recall out by size bucket.
  - Run a small ablation at `imgsz` 640 versus 960/1280 for both YOLO11 and YOLO26. Ultralytics metrics include mAP50-95; for small objects, also report recall at IoU 0.5.
  - STAL is a concrete hypothesis for why YOLO26 might beat YOLO11 on small or distant plates. Test it with the size-bucketed recall rather than assuming it.

### Gaps
- No ALPR paper with a quantitative input-resolution or tiling ablation was found within the search budget. A targeted search (e.g., "license plate detection input resolution ablation" or "SAHI license plate") is still needed.

---

## Q6. YOLO11 and YOLO26 architectures and COCO comparison

### Takeaway
On Ultralytics' official COCO numbers at 640 px, YOLO26 beats YOLO11 at every scale: +1.4 mAP (n) up to +2.8 mAP (x), with about 31% lower CPU ONNX latency for the nano model. The main changes are an NMS-free one-to-one head, DFL removal, ProgLoss, STAL and the MuSGD optimizer.

### Cited Findings
- **YOLO11 release:** Ultralytics released YOLO11 on Sept 27, 2024 — [Ultralytics YOLO11 docs](https://docs.ultralytics.com/models/yolo11/)
- **YOLO11 on COCO (640 px):**

  | Model | mAP50-95 | CPU ONNX (ms) | T4 TRT10 (ms) | Params (M) | FLOPs (B) |
  |---|---|---|---|---|---|
  | YOLO11n | 39.5 | 56.1 | 1.5 | 2.6 | 6.5 |
  | YOLO11s | 47.0 | 90.0 | 2.5 | 9.4 | 21.6 |
  | YOLO11m | 51.5 | 183.2 | 4.7 | 20.1 | 68.1 |
  | YOLO11l | 53.4 | 238.6 | 6.2 | 25.3 | 87.2 |
  | YOLO11x | 54.7 | 462.8 | 11.3 | 56.9 | 195.3 |

  Source: [Ultralytics YOLO11 docs](https://docs.ultralytics.com/models/yolo11/)
- **YOLO26 on COCO (640 px):**

  | Model | mAP50-95 | e2e (NMS-free) mAP50-95 | CPU ONNX (ms) | T4 TRT10 (ms) | Params (M) | FLOPs (B) |
  |---|---|---|---|---|---|---|
  | YOLO26n | 40.9 | 40.1 | 38.9 | 1.7 | 2.4 | 5.5 |
  | YOLO26s | 48.6 | 47.8 | 87.2 | 2.5 | 9.5 | 20.9 |
  | YOLO26m | 53.1 | 52.5 | 220.0 | 4.7 | 20.4 | 68.4 |
  | YOLO26l | 55.0 | 54.4 | 286.2 | 6.2 | 24.8 | 86.8 |
  | YOLO26x | 57.5 | 56.9 | 525.8 | 11.8 | 55.7 | 194.4 |

  Speeds were measured with the NMS-free head (`nms=False`); the default inference path still uses NMS — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- **Ultralytics feature list:**
  - DFL-free regression, which simplifies the head and export.
  - A one-to-one head for end-to-end NMS-free inference.
  - Progressive Loss, which shifts emphasis toward the inference-time head.
  - STAL for small objects.
  - MuSGD, a hybrid of SGD and Muon.
  - "Up to 43% faster CPU ONNX" for YOLO26n versus YOLO11n on an Intel Xeon at 2.00 GHz.
  - Source: [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- **Official paper:** G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon, M. E. Kalfaoglu, "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models," arXiv:2606.03748, June 2, 2026. It describes:
  - a dual-head design with native NMS-free inference;
  - DFL removal, giving a lighter head with an unconstrained regression range;
  - MuSGD, Progressive Loss and STAL;
  - 40.9–57.5 COCO mAP at 1.7–11.8 ms T4 TensorRT;
  - n/s/m/l/x scales across detect/segment/pose/classify/OBB.

  Source: [arXiv 2606.03748](https://arxiv.org/abs/2606.03748)
- **Third-party paper:** Sapkota, Cheppally, Sharda, Karkee, "YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection," arXiv:2509.25164 (v5) — [arXiv](https://arxiv.org/abs/2509.25164)
  - Its COCO table is captioned "Ultralytics YOLO26 performance metrics," so it is not an independent measurement.
  - It has no same-scale YOLO11 table; its YOLO26-over-YOLO11 claims are qualitative.
  - Its "43% faster" claim is attributed inconsistently (YOLO11/12 nano in one section, "previous YOLO versions" in the conclusion).
  - It describes ProgLoss as dynamically reweighting loss components. That differs from Ultralytics' description of shifting emphasis to the inference head; prefer the official one.
  - Its FLOPs differ slightly from the docs (e.g., n: 5.4 vs 5.5 B).
  - Source: [arXiv HTML v5](https://arxiv.org/html/2509.25164v5)
- **Overview paper:** Sapkota & Karkee, "Ultralytics YOLO Evolution: An Overview of YOLO27, YOLO26, YOLO11, YOLOv8, and YOLOv5," arXiv:2510.09653 (v4). The abstract lists YOLO26's DFL removal, ProgLoss, STAL, MuSGD and NMS-free inference, and reports preliminary YOLO27 COCO results of 42.3–60.4 mAP at 640 px — [arXiv](https://arxiv.org/abs/2510.09653)

### Inferences
- **Same-scale deltas (YOLO26 minus YOLO11, COCO mAP50-95, NMS path), computed from the docs tables:**

  | Scale | Delta (mAP) |
  |---|---|
  | n | +1.4 |
  | s | +1.6 |
  | m | +1.6 |
  | l | +1.6 |
  | x | +2.8 |

  The NMS-free e2e numbers are 0.6–0.8 lower than YOLO26's own NMS numbers.
- **Nano CPU latency:** 38.9 vs 56.1 ms, about 31% lower latency or about 1.44× throughput. This matches the "up to 43% faster" claim.
- Plates are a single class, and NMS matters mainly when boxes are dense or overlapping. The NMS-free head is therefore a deployment convenience more than an accuracy factor for us.
- **What it means for our project:**
  - Compare at the same scale (e.g., n vs n, s vs s), same `imgsz`, same epochs and same seed. Report both the NMS and e2e (`nms=False`) mAP for YOLO26.
  - Expect a small gap on a one-class task. COCO deltas of 1–3 mAP may shrink or vanish on plates. Any difference should be judged against run-to-run variance (multiple seeds if feasible).
  - MuSGD and ProgLoss change training dynamics. If the training recipe is fixed (e.g., `optimizer=auto`), say which optimizer each model actually used.

### Gaps
- No independent, non-Ultralytics COCO measurement of YOLO26 versus YOLO11 was found.
- The full text of arXiv 2606.03748 (ablations of STAL, ProgLoss and MuSGD, small-object AP) was not read.

---

## Q7. 2024–2026 papers applying YOLOv8 / YOLO11 to license plates

### Takeaway
Recent YOLOv8 plate papers report mAP50 around 0.92–0.94 and mAP50-95 around 0.67–0.68 on small Roboflow-style datasets. No peer-reviewed YOLO11 or YOLO26 plate-detection paper with mAP was confirmed.

### Cited Findings
- **Amin, Mumtaz, Bashir, Zaidi,** "Next-Generation License Plate Detection and Recognition System using YOLOv8," arXiv:2512.16826, Dec 18, 2025 — [arXiv HTML](https://arxiv.org/html/2512.16826v1)
  - **Data:** "LPR" Roboflow dataset with 1,500 images, split 1,050 / 225 / 225, one class, resized to 640×640.
  - **Training:** AdamW, learning rate 0.01, batch 64, 500 epochs.
  - **Test results:**

    | Variant | Precision | Recall | mAP50 | mAP50-95 |
    |---|---|---|---|---|
    | YOLOv8n | 0.964 | 0.876 | 0.918 | 0.669 |
    | YOLOv8s | 0.945 | 0.874 | 0.933 | 0.683 |
    | YOLOv8m | 0.946 | 0.912 | 0.940 | 0.670 |

  - The paper does not state whether COCO-pretrained weights were used.
- **arXiv 2510.25032,** "Efficient License Plate Recognition via Pseudo-Labeled Supervision with Grounding DINO and YOLOv8": YOLOv8 trained on Grounding-DINO pseudo-labels, reporting AP50:95 of 79.67% on CENPARMI — [arXiv](https://arxiv.org/pdf/2510.25032) [snippet only; not verified in full]
- **CEUR-WS Vol-4004 paper6:** compares YOLOv5 through YOLO11 for plate detection and reportedly picks YOLOv9 as the best accuracy/speed trade-off — [CEUR](https://ceur-ws.org/Vol-4004/paper6.pdf) [not read; PDF unparseable; from search snippet only]
- **arXiv 2410.22898:** YOLO11 for vehicle detection (not plates); reports YOLO11 beating YOLOv8 and YOLOv10 on smaller and more occluded vehicles — [arXiv](https://arxiv.org/html/2410.22898v1) [snippet only]
- **PMC11193752:** YOLOv8 + OCR for plate detection and recognition — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11193752/) [not read]

### Inferences
- These datasets (about 1.5k images) are far smaller than our 25.5k-image Open Images set, and they evaluate within-distribution only. Our cross-dataset OpenALPR-US test is a stronger evaluation than most recent YOLO plate papers.
- **What it means for our project:**
  - mAP50 ≈ 0.92–0.94 and mAP50-95 ≈ 0.67–0.68 (YOLOv8, 640 px, 1.5k images) is a rough sanity range. The large gap between mAP50 and mAP50-95 is typical for plates, because boxes are small and IoU is sensitive to a few pixels.
  - Our YOLO11 and YOLO26 plate results would partly fill a gap, since no YOLO26 plate paper was found.

### Gaps
- The per-model YOLOv5–YOLO11 numbers in CEUR Vol-4004 paper6 were not extracted.
- No 2026 YOLO26 plate-detection paper was found.

---

## Q8. Transfer learning (COCO-pretrained vs scratch) in plate detection

### Takeaway
No source read here directly compares COCO-pretrained and scratch training for plate detection. This remains an open gap that our project could fill with a small ablation.

### Cited Findings
- Laroca 2021 (portion read) does not say whether the networks were initialized from pretrained weights — [arXiv HTML](https://arxiv.org/html/1909.01754v4)
- Amin et al. 2025 (YOLOv8) do not say whether they used COCO-pretrained weights — [arXiv HTML](https://arxiv.org/html/2512.16826v1)
- Silva & Jung's repo trains WPOD-Net with the scripts provided (Adam, learning rate 0.001, 300k iterations); the pretrained status of the detector is not stated in the README — [GitHub](https://github.com/sergiomsilva/alpr-unconstrained)

### Inferences
- **What it means for our project:** the default Ultralytics workflow (`yolo11n.pt` / `yolo26n.pt`) is COCO-pretrained fine-tuning. A one-scale ablation (pretrained vs `.yaml` scratch, same epochs) would be a novel and cheap contribution. Expect pretrained weights to converge faster and generalize better to OpenALPR-US, but this is a hypothesis and not supported by any source read here.

### Gaps
- No primary evidence was found. Suggested follow-up searches: "license plate detection pretrained ImageNet COCO ablation" and "license plate detector transfer learning scratch comparison."
