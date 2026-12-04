# Detection is nearly solved, reading is not

The literature says plate **detection** is close to a solved problem on curated data and holds up well across datasets. Plate **reading** is where systems fail, and it fails hardest when the model was never trained on plates or is tested on a different dataset. A YOLO cascade reaches **99.45% average plate recall at IoU > 0.5 across eight public datasets** ([Laroca et al. 2021](https://arxiv.org/html/1909.01754v4)). Detection recall barely moves under leave-one-dataset-out testing (99.9% to 99.5%), but recognition falls from 82.4% to 74.5% on average and by as much as 28 points on one dataset ([Laroca et al. 2022](https://ar5iv.labs.arxiv.org/html/2201.00267)). For this ECE 488 project, that has three consequences. First, the YOLO11 vs. YOLO26 comparison will probably show small differences on one class, and the most informative detection number is recall on the independent OpenALPR-US set, not mAP on the Kaggle test split. Second, EasyOCR should be presented as an honest off-the-shelf baseline. It is a general CRNN that was not trained on plates, and plate-trained recognizers average 87–98%. Third, testing the state classifier on tolgadincer is a true cross-dataset test, and published dataset-bias work predicts a sizable drop there. The project also fills real gaps. No peer-reviewed YOLO26 plate-detection paper, no published transfer test from Open Images plates to OpenALPR-US, and no peer-reviewed 50-state classification benchmark on a public dataset turned up in this review.

## The project occupies the simplest point in the ALPR taxonomy

ALPR surveys divide the problem into plate detection, optional character segmentation, and character recognition. Deep-learning-era surveys further split methods into multi-stage cascades and single-stage or end-to-end systems ([Shashirangana et al.](https://orca.cardiff.ac.uk/id/eprint/147059/1/Automated_License_Plate_Recognition_A_Survey_on_Methods_and_Techniques.pdf); [Mufti & Shah 2021](https://mdpi.com/1424-8220/21/9/3028)). Newer reviews focus on neural methods and on in-the-wild problems such as fog, blur, rectification and synthetic data ([Khan et al. 2023](https://www.doaj.org/article/462ebfc1c852495ba7c59067b4b28465); [Ismail et al.](https://library.kab.ac.ug/Record/doaj-art-a76b387e23464cf5a18c94aa3099fa2a/Description)). Only the abstracts or snippets of these surveys were read, so they are useful for the taxonomy slide and not for numbers.

The project has three parts. The detector is a **single-stage, plate-only, one-class detector** that runs on full images. Recognition is a **segmentation-free CRNN (EasyOCR) used without fine-tuning**. The state classifier is an **appearance-only CNN**, whereas industry systems combine OCR of the state name, plate syntax and font cues. Each choice is the simplest available option, and the literature explains what each one gives up. The per-paper notes below record those trade-offs. The final section turns them into design decisions and slide content.

## Per-paper notes: plate detection

### Laroca et al. 2018, "A Robust Real-Time ALPR System Based on the YOLO Detector" (IJCNN 2018)

**Problem.** ALPR "in the wild," with both the camera and the vehicles moving, covering cars, motorcycles, buses and trucks ([arXiv](https://arxiv.org/abs/1802.09567)).

**Method.** A cascade of CNNs, each trained and fine-tuned for one ALPR stage. Character segmentation and recognition use a two-stage approach, and augmentation includes inverted plates and flipped characters ([arXiv](https://arxiv.org/abs/1802.09567)).

**Dataset.** This paper introduced **UFPR-ALPR**: 150 videos, 4,500 frames at 1920×1080, from three cameras. The split is 40% train, 40% test and 20% validation, and access requires an academic licence ([UFPR VRI](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/)).

**Key results.** End-to-end recognition was **93.53% on SSIG at 47 FPS**, ahead of OpenALPR at 93.03% and Sighthound at 89.80%. On UFPR-ALPR it was **78.33% at 35 FPS**, while commercial trial systems scored below 70% ([arXiv](https://arxiv.org/abs/1802.09567)). The abstract gives no separate plate-detection metric.

**What it means for us.** UFPR-ALPR is the standard "hard" benchmark to cite. The 78% figure shows how much harder moving cameras and high resolution make the task. Our plate-only detector is a deliberately simpler design than this vehicle-first cascade.

### Laroca et al. 2021, "An Efficient and Layout-Independent ALPR System Based on the YOLO Detector" (IET ITS 15(4))

**Problem.** Building one ALPR system that works across plate layouts from five regions without retuning for each region ([arXiv](https://arxiv.org/abs/1909.01754)).

**Method.** Three networks run in sequence:

| Stage | Network | Details |
|---|---|---|
| Vehicle detection | Modified YOLOv2 | 448×288 input, 2 classes |
| Plate detection and layout classification | Fast-YOLOv2 | 5.53 BFLOP, vs. 29.35 for YOLOv2 and 66.32 for YOLOv3 |
| Character recognition | CR-NET | 352×128 input |

Layout predictions below 0.75 confidence count as "undefined layout." Each layout sets a character count (American 4–7). Digit/letter swaps such as B↔8 are applied only to fixed-position formats ([arXiv HTML](https://arxiv.org/html/1909.01754v4)). The authors justify the vehicle-first stage explicitly: scenes contain many text blocks that look like plates, and **"LPs often occupy very small regions."** Augmentation includes no horizontal flips. Removing colour augmentation **"eliminated over half of the layout errors"** ([arXiv HTML](https://arxiv.org/html/1909.01754)).

**Dataset.** Eight public datasets: Caltech Cars 126, EnglishLP 509, UCSD-Stills 291, ChineseLP 411, AOLP 2,049, OpenALPR-EU 108, SSIG-SegPlate 2,000 and UFPR-ALPR 4,500. The authors also released 38,351 bounding boxes they labelled on 6,239 images ([arXiv HTML](https://arxiv.org/html/1909.01754v4)).

**Key results.**
- **Plate recall at IoU > 0.5:** 99.45 ± 0.33% on average. The US sets reach 99.13% (Caltech Cars) and 100% (UCSD-Stills), and the lowest is UFPR-ALPR at 98.67%.
- **End-to-end recognition:** 96.9% on average. The US sets score 98.7% (Caltech) and 98.0% (UCSD-Stills), against OpenALPR at 99.1% and 98.3% on the same sets.
- **Speed:** above 70 FPS on a Titan Xp.

Sources: [arXiv HTML](https://arxiv.org/html/1909.01754v4); [arXiv HTML](https://arxiv.org/html/1909.01754).

**What it means for us.** This is the main detection baseline. Our recall at IoU ≥ 0.5 on OpenALPR-US can be compared with it loosely, keeping the protocol difference in mind: theirs is a cascade evaluated within each dataset, ours is a single stage evaluated cross-dataset. The small-object and text-false-positive argument tells us what to look for in error analysis. The layout head is a template for a possible coarse "region" output.

### Silva & Jung 2018, "License Plate Detection and Recognition in Unconstrained Scenarios" (ECCV 2018, WPOD-Net)

**Problem.** Oblique views distort plates so much that axis-aligned crops break OCR ([ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php)).

**Method.** WPOD-Net runs after a vehicle detector. It regresses affine parameters for each plate, producing a quadrilateral that is warped to a frontal view before OCR ([arXiv 2509.06246, secondary](https://arxiv.org/pdf/2509.06246)). The training scripts in the official repository use Adam, learning rate 0.001 and 300k iterations ([GitHub](https://github.com/sergiomsilva/alpr-unconstrained)).

**Dataset.** Traditional benchmarks plus a challenging multi-region set with released manual annotations.

**Key results.** Without fine-tuning, it matches commercial systems on traditional datasets and beats both academic and commercial systems on hard ones. Only the abstract was read, so no figures are available.

**What it means for us.** This is the citation for "rectification helps OCR." Our Open Images boxes are axis-aligned, so corner supervision would require relabelling. Ultralytics OBB or a keypoint head followed by a perspective warp is the natural extension if time allows.

### Ultralytics YOLO11 (2024) and YOLO26 (Jocher et al., arXiv:2606.03748, 2026)

**Problem.** Real-time, general-purpose object detection.

**Method.** YOLO26 makes five changes relative to YOLO11:
- removes DFL (distribution focal loss) from box regression;
- adds a one-to-one head for NMS-free end-to-end inference;
- adds Progressive Loss, which shifts emphasis toward the inference-time head;
- adds **STAL**, a label-assignment scheme designed so that "the smallest objects" are not left without positive assignments;
- trains with the **MuSGD** optimizer, a hybrid of SGD and Muon.

Sources: [arXiv 2606.03748](https://arxiv.org/abs/2606.03748); [YOLO26 docs](https://docs.ultralytics.com/models/yolo26/).

**Dataset.** COCO, evaluated at 640 px.

**Key results.** YOLO26 beats YOLO11 at every scale on COCO mAP50-95 ([YOLO11 docs](https://docs.ultralytics.com/models/yolo11/); [YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)):

| Scale | YOLO11 | YOLO26 (NMS) | YOLO26 (NMS-free) | Delta (NMS) |
|---|---|---|---|---|
| n | 39.5 | 40.9 | 40.1 | +1.4 |
| s | 47.0 | 48.6 | 47.8 | +1.6 |
| m | 51.5 | 53.1 | 52.5 | +1.6 |
| l | 53.4 | 55.0 | 54.4 | +1.6 |
| x | 54.7 | 57.5 | 56.9 | +2.8 |

YOLO26n runs at 38.9 ms CPU ONNX latency vs. 56.1 ms for YOLO11n, about 31% lower. A third-party YOLO26 paper reuses the Ultralytics numbers and is not an independent measurement ([Sapkota et al.](https://arxiv.org/html/2509.25164v5)).

**What it means for us.** A COCO gain of 1–3 mAP may shrink or disappear on a single class, so it should be judged against variation between seeds. STAL is a testable hypothesis for YOLO26 doing better on small or distant plates. The NMS-free head matters little for one class of rarely overlapping boxes, so it is mostly a deployment convenience. No independent YOLO26-vs-YOLO11 benchmark was found.

### Amin et al. 2025, "Next-Generation License Plate Detection and Recognition System using YOLOv8" (arXiv:2512.16826)

**Problem.** Plate detection and recognition with current YOLO models.

**Method.** YOLOv8 n/s/m trained with AdamW, learning rate 0.01, batch 64, 500 epochs, 640×640 input ([arXiv HTML](https://arxiv.org/html/2512.16826v1)).

**Dataset.** A one-class Roboflow "LPR" set of 1,500 images, split 1,050 / 225 / 225.

**Key results.**

| Model | mAP50 | mAP50-95 |
|---|---|---|
| YOLOv8n | 0.918 | 0.669 |
| YOLOv8s | 0.933 | 0.683 |
| YOLOv8m | 0.940 | 0.670 |

The paper does not say whether the weights were pretrained ([arXiv HTML](https://arxiv.org/html/2512.16826v1)).

**What it means for us.** This is a sanity range for recent YOLO plate detectors. The roughly 0.25 gap between mAP50 and mAP50-95 is typical for small boxes, where a few pixels change IoU a lot. Our 25.5k-image training set and cross-dataset test are a stronger setup than this 1.5k-image, in-distribution evaluation.

### morsetechlab YOLOv11 license-plate model card (Hugging Face)

**Problem and method.** YOLOv11x fine-tuned on Roboflow's 10,125-image "License Plate Recognition Dataset" ([HF card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)).

**Key results.** P 0.9893, R 0.9508, **mAP50 0.9813, mAP50-95 0.7260**. The card itself warns that the split has **train/test contamination**: the same source images appear in both splits with only minor augmentation ([HF card](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)).

**What it means for us.** This is the closest published YOLO11 plate number, and a cautionary example. Our Kaggle set also merges Roboflow sources, so its own test split may be similarly optimistic.

## Per-paper notes: plate recognition and OCR

### Shi, Bai & Yao 2015, CRNN (arXiv:1507.05717), and EasyOCR

**Problem.** Recognizing sequences of arbitrary length in scene text without segmenting characters ([arXiv](https://arxiv.org/abs/1507.05717)).

**Method.** Grayscale input normalized to 32 px high, a 7-layer VGG-style CNN, two bidirectional LSTM layers with 256 units each, and CTC transcription. The model has 8.3M parameters ([arXiv HTML](https://arxiv.org/html/1507.05717v1)).

**Dataset.** Trained only on Jaderberg's synthetic 8M-word set, with no real-data fine-tuning.

**Key results.** Lexicon-free accuracy is 78.2% on IIIT5k and 86.7% on IC13 ([arXiv HTML](https://arxiv.org/html/1507.05717v1)). On plates, CRNN was **second-lowest of 12 recognizers at 87.1%** even when trained on plates ([Laroca et al. 2023](https://arxiv.org/html/2309.04331v2)).

**EasyOCR.** EasyOCR's recognizer **is a CRNN** (ResNet/VGG, then LSTM, then CTC), trained with a modified clovaai deep-text-recognition-benchmark pipeline. Its text detector is **CRAFT** by default ([EasyOCR GitHub](https://github.com/JaidedAI/EasyOCR)). Useful options are `allowlist`, `decoder='beamsearch'`, `mag_ratio`, `min_size` (default 10 px), `contrast_ths`/`adjust_contrast`, and `rotation_info`. `recognize()` skips CRAFT and treats the whole crop as one text box ([EasyOCR docs](https://www.jaided.ai/easyocr/documentation/)).

**What it means for us.** Our pipeline runs two detectors: YOLO finds the plate, then CRAFT runs again inside the crop and picks up state names, slogans and stickers. Restricting `allowlist` to A–Z and 0–9, keeping only the tallest text box (or calling `recognize()` on single-line plates), and using beam search are cheap fixes that can be tested as an ablation. Since even a plate-trained CRNN tops out around 87%, a CRNN that was never trained on plates should score lower.

### Zherzdev & Gruzdev 2018, LPRNet (arXiv:1806.10447)

**Problem.** Real-time plate recognition without character segmentation and without RNNs.

**Method.** A lightweight CNN trained end-to-end.

**Dataset.** Chinese plates; the abstract does not name the dataset.

**Key results.** Up to **95% accuracy**, at 3 ms per plate on a GTX 1080 and 1.3 ms on an i7-6700K CPU ([arXiv](https://arxiv.org/abs/1806.10447)). Only the abstract was read.

**What it means for us.** This is the standard "small dedicated plate reader," worth citing as the path for embedded or camera use. It needs plate-text labels, which the detection dataset lacks. The 222 OpenALPR-US files do include plate strings.

### PARSeq (Bautista & Atienza, ECCV 2022) and TrOCR (Li et al., arXiv:2109.10282)

**Problem.** General scene text recognition (PARSeq) and pretrained transformer OCR (TrOCR).

**Method.** PARSeq learns an ensemble of autoregressive language models through permutation language modelling ([arXiv](https://arxiv.org/abs/2207.06966)). TrOCR pairs a pretrained image Transformer encoder with a text Transformer decoder ([arXiv](https://arxiv.org/abs/2109.10282)).

**Key results.** PARSeq reaches 91.9% average benchmark accuracy when trained on synthetic data and 96.0% when trained on real data ([arXiv](https://arxiv.org/abs/2207.06966)). Plate fine-tunes, seen only in search snippets and not verified, report:
- PARSeq at **about 73% before and 95.8% after** fine-tuning on Indian truck plates ([arXiv 2211.13194](https://arxiv.org/pdf/2211.13194));
- a fine-tuned TrOCR that failed on plates starting with an unseen letter ([HF card](https://huggingface.co/DunnBC22/trocr-base-printed_license_plates_ocr)).

**What it means for us.** Fine-tuning on plates matters more than the choice of architecture, which makes PARSeq-tiny on our crops the most promising upgrade over EasyOCR. Autoregressive decoders learn plate syntax, which is risky for the many US state formats.

### Laroca et al. 2023, "Leveraging Model Fusion for Improved License Plate Recognition" (CIARP 2023, arXiv:2309.04331)

**Problem.** Whether combining several recognizers beats the best single one.

**Method.** 12 recognizers, combined by sequence-level majority vote with a highest-confidence tiebreak. Scoring is at plate level, so one wrong character makes the plate wrong ([arXiv HTML](https://arxiv.org/html/2309.04331v2)).

**Dataset.** Eight datasets evaluated within-dataset. Four test-only sets (OpenALPR-EU, PKU, CD-HARD, CLPD) are evaluated cross-dataset.

**Key results.**
- Best single model within datasets: **ViTSTR-Base at 92.4%**; CRNN scored 87.1%.
- Fusing the top 8 models: **97.6%**.
- Cross-dataset: best single model 87.6%, fusion above 90%.
- Recommendation: combine 4–6 models.

Source: [arXiv HTML](https://arxiv.org/html/2309.04331v2).

**What it means for us.** A cheap extension is to vote across EasyOCR runs on 2–3 preprocessed versions of each crop, or across EasyOCR plus a second engine. For the camera project, voting across consecutive frames applies the same idea.

### Laroca et al. 2026, "Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion" (IET ITS, DOI 10.1049/itr2.70086, arXiv:2601.07671)

**Problem.** How much synthetic plates help recognizers across 16 models and 12 datasets.

**Method.** Three kinds of synthetic data are added to real plates:
- template rendering (100k images);
- character permutation (300k);
- pix2pix GAN images filtered by OCR (300k).

The study also compares rectified and unrectified plates ([arXiv HTML](https://arxiv.org/html/2601.07671v1)).

**Key results.**
- The average over models rises from **84.5% (real only) to 94.9% (real + all synthetic)**. With rectification it rises from 88.1% to 96.4%. Synthetic templates alone score well under 50%.
- **TRBA and STAR-Net reach 97.9%** within datasets. TRBA scores 92.9% cross-dataset.
- End-to-end, **commercial OpenALPR scores 92.6%** and Sighthound 83.7%, against 97.9% for the best system.
- With only 10% of the real data, adding synthetic data takes STAR-Net from 1.3% to 94.6%.

Source: [arXiv HTML](https://arxiv.org/html/2601.07671v1).

**What it means for us.** This paper supplies the ceiling numbers for the OCR slide. Rectification is worth about 3.6 points on real data, the strongest evidence for any preprocessing step. If the team ever fine-tunes a recognizer, rendering US-style template plates and mixing them with real crops is the cheapest form of synthetic data.

### Shpir, Shvai & Nakib 2024, "License Plate Images Generation with Diffusion Models" (ECAI 2024, arXiv:2501.03374)

**Problem, method and dataset.** A diffusion model trained on Ukrainian plates. The authors released a 10,000-image synthetic set ([arXiv](https://arxiv.org/abs/2501.03374)).

**Key results.** Adding pseudo-labelled synthetic images gave **+3% recognition accuracy**. Models trained only on synthetic data showed a gap.

**What it means for us.** Related work only; diffusion generation is out of scope for this project.

### VehiclePaliGemma (arXiv:2412.14197)

**Problem and method.** A fine-tuned vision-language model (PaliGemma) for hard Malaysian plates, compared against GPT-4o, Gemini, Claude 3.5 Sonnet and others.

**Key results.** **87.6% accuracy at about 7 FPS on an A100** ([arXiv](https://arxiv.org/abs/2412.14197)). A search snippet of the same paper, not verified, gives off-the-shelf results on 258 plates: **EasyOCR 87/258 (about 34%)**, Tesseract 97/258 and KerasOCR 107/258 ([arXiv PDF](https://arxiv.org/pdf/2412.14197)).

**What it means for us.** This is the only EasyOCR plate number found in this review. It is from a different country and a hard dataset, but it supports presenting EasyOCR modestly.

## Per-paper notes: datasets, evaluation and bias

### Laroca et al. 2022, "On the Cross-dataset Generalization in License Plate Recognition" (VISAPP 2022, arXiv:2201.00267)

**Problem.** Whether the usual within-dataset splits overstate ALPR performance.

**Method.** 12 OCR models plus a YOLOv4 detector (672×416 input; a detection counts as correct at IoU ≥ 0.5). Each is evaluated with traditional splits and with leave-one-dataset-out (LODO) testing. OpenALPR-EU is used only as a test set, never for training ([ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267)).

**Dataset.** Nine datasets. This paper introduced **RodoSol-ALPR**: 20,000 toll-plaza images, annotated with the four plate corners ([GitHub](https://github.com/raysonlaroca/rodosol-alpr-dataset)).

**Key results.**
- Recognition averages **82.4% with traditional splits and 74.5% under LODO**. The largest drops are AOLP (−28.1 points) and EnglishLP (−16.8). The US set UCSD-Stills falls from 90.4% to 82.6%.
- **Detection recall changes only from 99.9% to 99.5%.**

Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/2201.00267).

**What it means for us.** Using OpenALPR-US only for testing follows the OpenALPR-EU convention exactly. The paper predicts a modest detection drop and a much larger recognition drop out of distribution.

### Laroca et al. 2022, "A First Look at Dataset Bias in License Plate Recognition" (SIBGRAPI 2022, arXiv:2208.10657)

**Problem.** Whether plate datasets carry identifiable signatures.

**Method.** A lightweight classifier, DC-NET, is trained to predict which of four Brazilian or four Chinese datasets a plate image came from.

**Key results.** It identifies the source dataset with **95.2% (Brazil) and 95.9% (China)** accuracy, against 25% chance. Bias comes from camera setup, compression and annotation conventions ([ar5iv](https://ar5iv.labs.arxiv.org/html/2208.10657)).

**What it means for us.** This directly predicts that a state classifier trained on gpiosenka and tested on tolgadincer will drop sharply. The report should present that test as a generalization test, not as a standard test score.

### Laroca et al. 2023, "Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition" (IJCNN 2023, arXiv:2304.04653)

**Problem.** Different images of the same plate appearing in both the training and test splits.

**Method.** The authors compare rectified plate crops by pixel-space distance to find near-duplicates, then retrain six models on fair splits.

**Key results.** Share of test images that have a near-duplicate in training:

| Test set | Near-duplicates |
|---|---|
| AOLP-A | 46.9% |
| AOLP-B | 67.6% |
| CCPD | 19.1% (29,943 images) |

Fixing the splits cut accuracy by up to **3.64 points on AOLP and 5.20 points on CCPD**, and changed the model rankings ([ar5iv](https://ar5iv.labs.arxiv.org/html/2304.04653)).

**What it means for us.** Run a perceptual-hash check for near-duplicates in three places: Kaggle train vs. test, gpiosenka train vs. test, and gpiosenka vs. tolgadincer. It is a cheap, citable rigor slide.

### Xu et al. 2018, CCPD (ECCV 2018)

**Problem and dataset.** A large Chinese parking-lot benchmark of over 300k images. Labels are encoded in the filenames, and the dataset includes hard test subsets (Blur, Rotate, Tilt, Challenge) ([GitHub](https://github.com/detectRecog/CCPD)).

**Protocol.** A detection counts as correct at **IoU > 0.7**, stricter than the usual 0.5. A read counts only if **all characters are correct** ([GitHub](https://github.com/detectRecog/CCPD)).

**What it means for us.** This defines the strict end of the metric conventions. If OpenALPR-US results look saturated at IoU 0.5, reporting recall at IoU 0.7 adds discrimination.

### Datasets the project uses (dataset cards)

**Kaggle Large License Plate Detection Dataset.** Scraped from Open Images and merged with Roboflow datasets. The splits are 25,500 / 1,000 / 400, which sum to 26,900 even though the page states a total of 27,900. Labels are in YOLO format and the listed licence is CC0 ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset)). Upstream, Open Images annotations are CC BY 4.0 and the images are CC BY 2.0, with no per-image warranty ([Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)), so the project should credit Open Images rather than treat the data as public domain.

**OpenALPR US end-to-end set.** **222 JPGs with 222 one-line annotations** giving x, y, w, h in pixels plus the plate text, one box per file, under AGPL-3.0 ([GitHub API](https://api.github.com/repos/openalpr/benchmarks/contents/endtoend/us)). An image with a second visible plate will register a correct second detection as a false positive.

**gpiosenka state dataset.** 56 classes (50 states, DC and 5 territories), 128×224 tight crops in which the plate fills at least 90% of the image, deduplicated, CC0 ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/gpiosenka/us-license-plates-image-classification)).

**tolgadincer state dataset.** 51 classes. Images come from Wikipedia and plateshack.com and include plates going back to the early 1900s. CC BY-SA 4.0 ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/tolgadincer/us-license-plates)).

## Per-paper notes: US state identification and training practice

### Reddy & Liu 2026, "Physics-Grounded Monocular Vehicle Distance Estimation Using Standardized License Plate Typography" (arXiv:2604.12239)

**Problem.** Character height on a plate is set by the issuing state, so estimating distance from plate text requires knowing the state ([arXiv HTML](https://arxiv.org/html/2604.12239)).

**Method.** A three-stage cascade over **127 designs for 51 jurisdictions**:
1. EasyOCR reads the top and bottom strips of the plate and matches the text against stored state markers.
2. HSV colour scoring compares the plate against each state's designs.
3. A **MobileNetV3-Small** classifier (128×256 input, 51 classes) is trained by freezing the backbone for 5 epochs at learning rate 1e-3, then fine-tuning fully for 45 epochs with cosine decay from 1e-4. Augmentation is ±10° rotation, brightness, colour jitter and random erasing.

**Key results.** **94.7% state identification accuracy** for the full cascade. The paper names NC vs. OH as a confusion pair and lists three active Michigan designs.

**What it means for us.** This is the closest published state-ID baseline and a ready-made, citable training recipe. Our CNN corresponds to stage 3 alone, so a lower score than the full cascade is expected and can be explained.

### Burry & Kozitsky, Xerox/Conduent patents US9082037B2 (2015) and US9405985B1 (2016)

**Problem.** Determining the issuing state for tolling, where many states share character formats; NY and PA both use LLL-NNNN, for example ([US9405985B1](https://patents.google.com/patent/US9405985B1/en)).

**Method.**
- **US9082037B2:** font-specific OCR engines and plate-syntax priors, fused with a Bayesian posterior ([US9082037B2](https://patents.google.com/patent/US9082037B2/en)).
- **US9405985B1:** for format collisions, a HOG+SVM font classifier on the single most discriminative character.

**Dataset.** 5,000 plates from a New Hampshire tolling site.

**Key results.** In US9405985B1, state-ID error fell **from 6.47% to 2.64%** for plates whose characters were read correctly. US9082037B2 cites 99.5% as a typical accuracy requirement in transportation-agency proposals.

**What it means for us.** Real systems treat the state as an OCR-plus-syntax-plus-appearance problem, and the appearance-only CNN is one component of that. A slide-worthy extension is to feed the predicted state into a state-specific regex and confusion map for the OCR output.

### Angara 2015, MS thesis, UT Tyler

**Problem.** Reading both the plate number and the state on US plates with deep learning. The thesis notes that existing ALPR systems "do little for the state recognition problem" ([ScholarWorks](https://scholarworks.uttyler.edu/ee_grad/30)). No figures were available from the landing page.

### Kornblith, Shlens & Le 2019, "Do Better ImageNet Models Transfer Better?" (CVPR 2019)

**Key results.** Across 16 networks and 12 datasets, ImageNet accuracy correlates with fine-tuned transfer accuracy at **r = 0.96**. On small fine-grained datasets, ImageNet pretraining gave minimal benefit ([arXiv](https://arxiv.org/abs/1805.08974)).

**What it means for us.** We should expect ResNet-50 or EfficientNet to beat MobileNet, with a smaller margin than ImageNet rankings suggest.

### Müller, Kornblith & Hinton 2019, "When Does Label Smoothing Help?" (NeurIPS 2019)

**Key results.** Label smoothing improves generalization and calibration and tightens the feature clusters for each class, but it makes the model a worse teacher for distillation ([arXiv](https://arxiv.org/abs/1906.02629)).

**What it means for us.** Label smoothing of 0.1 is a reasonable default for the 56-class classifier. If it is used, report calibration (ECE) alongside accuracy.

### Ghiasi et al. 2021, "Simple Copy-Paste is a Strong Data Augmentation Method" (CVPR 2021)

**Key results.** Pasting objects at random positions, without modelling context, gives **+1.5 box AP** over the previous state of the art on COCO ([arXiv](https://arxiv.org/abs/2012.07177)).

**What it means for us.** This justifies Ultralytics mosaic and copy-paste. It also opens an option: paste gpiosenka plates onto vehicle scenes to create detector data that carries state labels.

## Published baselines and the design choices they support

The table gathers the numbers this project can put next to its own on a "how do we compare" slide. Protocols differ, so each comparison should be labelled loose.

| Component | Published baseline | Protocol | Our comparable number |
|---|---|---|---|
| Plate detection | 99.45% recall at IoU > 0.5, 8-dataset average; 99.13% Caltech, 100% UCSD-Stills ([Laroca 2021](https://arxiv.org/html/1909.01754v4)) | Cascade, within-dataset | Recall at IoU ≥ 0.5 on OpenALPR-US |
| Plate detection, cross-dataset | YOLOv4 recall 99.9% → 99.5% under LODO ([Laroca 2022](https://ar5iv.labs.arxiv.org/html/2201.00267)) | Leave-one-dataset-out | Kaggle test → OpenALPR-US drop |
| YOLO plate mAP | YOLOv8 mAP50 0.918–0.940, mAP50-95 0.669–0.683 ([Amin 2025](https://arxiv.org/html/2512.16826v1)); YOLOv11x 0.981 / 0.726, contaminated split ([HF](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)) | In-distribution, 640 px | mAP50 / mAP50-95 on the Kaggle test split |
| YOLO11 vs. YOLO26 | +1.4 to +2.8 COCO mAP50-95 at the same scale; nano CPU latency 56.1 → 38.9 ms ([docs](https://docs.ultralytics.com/models/yolo26/)) | COCO, 640 px | Same-scale delta on plates |
| OCR, plate-trained | CRNN 87.1%, ViTSTR 92.4%, fusion 97.6% ([Laroca 2023](https://arxiv.org/html/2309.04331v2)); TRBA 97.9% within-dataset, 92.9% cross-dataset ([Laroca 2026](https://arxiv.org/html/2601.07671v1)) | Exact plate match | EasyOCR exact match on the 222 OpenALPR-US crops |
| OCR, commercial | OpenALPR 92.6%, Sighthound 83.7% end-to-end ([Laroca 2026](https://arxiv.org/html/2601.07671v1)) | 8-dataset average | Our end-to-end rate |
| OCR, off-the-shelf | EasyOCR about 34%, Tesseract about 38%, on hard Malaysian plates ([arXiv 2412.14197](https://arxiv.org/pdf/2412.14197), snippet, unverified) | Exact match | EasyOCR with and without the allowlist and upscaling |
| State ID | 94.7% for a 51-class OCR + colour + MobileNetV3 cascade ([Reddy & Liu 2026](https://arxiv.org/html/2604.12239)); 2.64–6.47% error in NH tolling ([US9405985B1](https://patents.google.com/patent/US9405985B1/en)) | Different data | Accuracy on gpiosenka test and on tolgadincer (51 shared classes) |
| Cross-dataset penalty | Recognition 82.4% → 74.5% under LODO; dataset-ID accuracy about 95% ([Laroca 2022](https://ar5iv.labs.arxiv.org/html/2201.00267); [Laroca 2022b](https://ar5iv.labs.arxiv.org/html/2208.10657)) | — | gpiosenka → tolgadincer drop |

### Detector

The plate-only, single-stage design is defensible because detection transfers well across datasets. The literature's main warnings are about small plates and text that looks like a plate ([Laroca 2021](https://arxiv.org/html/1909.01754v4)). That points to three cheap analyses:
- recall broken down by plate size;
- a comparison at `imgsz` 640 vs. 960 or 1280;
- a look at false positives on signs and other text.

The size breakdown is also the right test of whether YOLO26's STAL helps.

For the YOLO11 vs. YOLO26 comparison, keep the scale, image size, epoch count and seed the same. Report YOLO26 with and without NMS. Note which optimizer each model actually used, because MuSGD changes training dynamics. Treat any gap under about one point as noise unless runs with several seeds say otherwise.

Pretrained vs. from-scratch initialization has no published plate-specific comparison in the sources read. A one-scale run of `.pt` vs. `.yaml` training would be a small original contribution.

### Metrics

Report mAP50, which lines up with the ALPR convention of IoU ≥ 0.5, alongside mAP50-95 as the YOLO standard. Add recall at IoU ≥ 0.5 on OpenALPR-US, and optionally recall at IoU > 0.7 in the CCPD style. For OCR, report exact plate-level match as the headline metric and character error rate (CER) as the secondary one. For the state classifier, report top-1 accuracy and macro-F1 on the 51 classes the two datasets share, with the 5 territory outputs masked.

### OCR

The literature supports presenting EasyOCR as a general scene-text CRNN that was not trained on plates. The cheap improvements are:
- an A–Z and 0–9 allowlist;
- upscaling small crops (`mag_ratio=2`) and padding them a few pixels;
- keeping the tallest text box so the state name and slogan are ignored;
- beam-search decoding;
- voting across preprocessed variants of the crop, in the spirit of Laroca's fusion result.

The engineering inferences in the notes suggest sorting two-line plates by y and then x before concatenating. They also suggest correcting character confusions (0/O, 1/I, 8/B) only with a state-specific format, which the state classifier makes possible. No primary source quantifies either gain for US plates.

### State classifier

Use ImageNet-pretrained backbones with a two-phase schedule: freeze the backbone, then fine-tune everything with cosine learning-rate decay, following Reddy & Liu's recipe. **Do not flip images horizontally**, and avoid hue shifts: colour is a primary state cue, and removing colour augmentation halved Laroca's layout errors. Add augmentation that mimics real camera crops (perspective, blur, JPEG artefacts, margin padding, occlusion of the top and bottom strips). This prepares the classifier for YOLO crops, which are looser and blurrier than gpiosenka's tight crops.

## Conclusion

The literature changes what counts as the project's headline result. On curated data, the field treats detection as nearly saturated, and in-distribution mAP on web-scraped, Roboflow-merged data is suspect because of contamination. The most credible detection figure is therefore cross-dataset recall on the 222 OpenALPR-US images, broken down by plate size. Likewise, the most interesting state-classifier number is the tolgadincer score, not the gpiosenka test score. Dataset-bias research predicts a large gap between the two, and documenting that gap is a contribution in itself.

The open questions worth flagging in the presentation are ones no source here answers. One is whether YOLO26's small-object label assignment helps on plates. Another is how much COCO pretraining matters for plate detection. A third is how far EasyOCR falls on US plates compared with the 87–98% achieved by plate-trained recognizers. Two caveats apply to the evidence. Several cited numbers come from abstracts or search snippets: the EasyOCR Malaysian result, the PARSeq fine-tune gain, and WPOD-Net's figures. Neither YOLO26 nor US 50-state classification has an independent, peer-reviewed benchmark.

## References

Amin, Mumtaz, Bashir, Zaidi. "Next-Generation License Plate Detection and Recognition System using YOLOv8." arXiv:2512.16826, 2025. https://arxiv.org/html/2512.16826v1

Angara, N. S. S. "Automatic License Plate Recognition Using Deep Learning Techniques." MS thesis, UT Tyler, 2015. https://scholarworks.uttyler.edu/ee_grad/30

Bautista, D., Atienza, R. "Scene Text Recognition with Permuted Autoregressive Sequence Models" (PARSeq). ECCV 2022, arXiv:2207.06966. https://arxiv.org/abs/2207.06966

Burry, A. M., Kozitsky, V. "Method and system for automatically determining the issuing state of a license plate." US9082037B2, 2015. https://patents.google.com/patent/US9082037B2/en

Burry, A. M., Kozitsky, V. "Leveraging character-by-character image classifiers to improve license plate state identification." US9405985B1, 2016. https://patents.google.com/patent/US9405985B1/en

EasyOCR (JaidedAI). Repository and API documentation. https://github.com/JaidedAI/EasyOCR ; https://www.jaided.ai/easyocr/documentation/

Ghiasi, G. et al. "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation." CVPR 2021, arXiv:2012.07177. https://arxiv.org/abs/2012.07177

Ismail et al. "ALPR in In-the-Wild Scenarios: A Comprehensive Review, Open Issues, and Future Directions." IEEE Access. https://library.kab.ac.ug/Record/doaj-art-a76b387e23464cf5a18c94aa3099fa2a/Description

Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., Kalfaoglu, M. E. "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models." arXiv:2606.03748, 2026. https://arxiv.org/abs/2606.03748

Khan et al. Neural-network ALPR review. IEEE Access, 2023. https://www.doaj.org/article/462ebfc1c852495ba7c59067b4b28465

Kornblith, S., Shlens, J., Le, Q. V. "Do Better ImageNet Models Transfer Better?" CVPR 2019, arXiv:1805.08974. https://arxiv.org/abs/1805.08974

Laroca, R. et al. "A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector." IJCNN 2018, arXiv:1802.09567. https://arxiv.org/abs/1802.09567

Laroca, R. et al. "An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector." IET ITS 15(4):483–503, 2021, arXiv:1909.01754. https://arxiv.org/abs/1909.01754

Laroca, R. et al. "On the Cross-dataset Generalization in License Plate Recognition." VISAPP 2022, arXiv:2201.00267. https://ar5iv.labs.arxiv.org/html/2201.00267

Laroca, R., Santos, M., Estevam, V., Luz, E., Menotti, D. "A First Look at Dataset Bias in License Plate Recognition." SIBGRAPI 2022, arXiv:2208.10657. https://ar5iv.labs.arxiv.org/html/2208.10657

Laroca, R., Estevam, V., Britto Jr., A. S., Minetto, R., Menotti, D. "Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition." IJCNN 2023, arXiv:2304.04653. https://arxiv.org/abs/2304.04653

Laroca, R., Zanlorensi, L. A., Estevam, V., Minetto, R., Menotti, D. "Leveraging Model Fusion for Improved License Plate Recognition." CIARP 2023, arXiv:2309.04331. https://arxiv.org/html/2309.04331v2

Laroca, R., Estevam, V., Moreira, G. J. P., Minetto, R., Menotti, D. "Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion: A Comprehensive Evaluation." IET ITS, DOI 10.1049/itr2.70086, arXiv:2601.07671. https://arxiv.org/html/2601.07671v1

morsetechlab. "yolov11-license-plate-detection" model card. Hugging Face. https://huggingface.co/morsetechlab/yolov11-license-plate-detection

Mufti, N., Shah, S. A. A. Automatic number plate recognition survey. Sensors 21(9):3028, 2021. https://mdpi.com/1424-8220/21/9/3028

Müller, R., Kornblith, S., Hinton, G. "When Does Label Smoothing Help?" NeurIPS 2019, arXiv:1906.02629. https://arxiv.org/abs/1906.02629

Open Images V7, facts and figures. https://storage.googleapis.com/openimages/web/factsfigures_v7.html

OpenALPR benchmarks repository (endtoend/us). https://github.com/openalpr/benchmarks

Reddy, M. L., Liu, Z. "Physics-Grounded Monocular Vehicle Distance Estimation Using Standardized License Plate Typography." arXiv:2604.12239, 2026. https://arxiv.org/abs/2604.12239

RodoSol-ALPR dataset. https://github.com/raysonlaroca/rodosol-alpr-dataset

Sapkota, R. et al. "YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection." arXiv:2509.25164. https://arxiv.org/abs/2509.25164

Shashirangana, J. et al. "Automated License Plate Recognition: A Survey on Methods and Techniques." IEEE Access. https://orca.cardiff.ac.uk/id/eprint/147059/1/Automated_License_Plate_Recognition_A_Survey_on_Methods_and_Techniques.pdf

Shi, B., Bai, X., Yao, C. "An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition" (CRNN). arXiv:1507.05717, 2015. https://arxiv.org/abs/1507.05717

Shpir, M., Shvai, N., Nakib, A. "License Plate Images Generation with Diffusion Models." ECAI 2024, arXiv:2501.03374. https://arxiv.org/abs/2501.03374

Silva, S. M., Jung, C. R. "License Plate Detection and Recognition in Unconstrained Scenarios" (WPOD-Net). ECCV 2018. https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sergio_Silva_License_Plate_Detection_ECCV_2018_paper.php ; code: https://github.com/sergiomsilva/alpr-unconstrained

Ultralytics YOLO11 documentation. https://docs.ultralytics.com/models/yolo11/

Ultralytics YOLO26 documentation. https://docs.ultralytics.com/models/yolo26/

VehiclePaliGemma. arXiv:2412.14197. https://arxiv.org/abs/2412.14197

Xu, Z. et al. "Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline" (CCPD). ECCV 2018. https://github.com/detectRecog/CCPD

Zherzdev, S., Gruzdev, A. "LPRNet: License Plate Recognition via Deep Neural Networks." arXiv:1806.10447, 2018. https://arxiv.org/abs/1806.10447

Kaggle datasets: fareselmenshawii/large-license-plate-dataset (https://www.kaggle.com/api/v1/datasets/view/fareselmenshawii/large-license-plate-dataset); gpiosenka/us-license-plates-image-classification (https://www.kaggle.com/datasets/gpiosenka/us-license-plates-image-classification); tolgadincer/us-license-plates (https://www.kaggle.com/api/v1/datasets/view/tolgadincer/us-license-plates).
