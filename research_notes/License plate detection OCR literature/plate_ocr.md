# License Plate Recognition (OCR on cropped plates): Literature Notes

Scope: reading the characters on a cropped plate. Project context: YOLO plate detector, then crop, then off-the-shelf EasyOCR reads the plate (a separate CNN classifies the US state). The student also has a separate OCR camera project.

Read status legend: [FULL] = full text (or the relevant results sections) read via arXiv HTML. [ABS] = abstract or landing page only; details beyond the abstract are not verified.

---

## Q1. CRNN + CTC (Shi, Bai, Yao) and what EasyOCR actually uses

### Takeaway
EasyOCR's recognizer is a CRNN: a CNN feature extractor (ResNet or VGG), an LSTM sequence model, and CTC decoding. Its detector is CRAFT by default, with DBNet optional. This design comes directly from Shi et al.'s CRNN, an 8.3M-parameter model trained only on synthetic English words. EasyOCR was not trained on license plates.

### Cited Findings
**Paper: Shi, B., Bai, X., Yao, C. "An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition." arXiv:1507.05717 (2015). Published in IEEE TPAMI 2017 (venue from my own knowledge, not checked against the page). [FULL]**
- Problem: scene text recognition treated as image-based sequence recognition. It handles sequences of arbitrary length without character segmentation, and it can run without a lexicon. — [arXiv abs](https://arxiv.org/abs/1507.05717)
- Architecture: grayscale input scaled to height 32 (100x32 during training). A 7-layer VGG-style conv stack whose 3rd and 4th pooling layers use 1x2 windows, which keeps horizontal resolution. Batch norm follows conv layers 5 and 6. Two bidirectional LSTM layers with 256 hidden units each produce a per-frame label distribution. CTC is the transcription layer. Lexicon-based decoding searches a BK-tree with edit distance δ=3. — [arXiv HTML](https://arxiv.org/html/1507.05717v1)
- Training data: only the Synth dataset of Jaderberg et al. (8M images). The model is not fine-tuned on real data. Training took about 50 hours. — [arXiv HTML](https://arxiv.org/html/1507.05717v1)
- Results (word accuracy %): IIIT5k 97.6 / 94.4 / 78.2 (50-word lexicon / 1k lexicon / none). SVT 96.4 / 80.8 (50 / none). IC03 98.7 / 97.6 / 95.5 / 89.4 (50 / Full / 50k / none). IC13 86.7 (none). — [arXiv HTML](https://arxiv.org/html/1507.05717v1)
- Size and speed: 8.3M parameters (about 33 MB), against 490M and 304M for the CNN baselines it compares to. Average test time is 0.16 s per sample without a lexicon (2015 hardware). — [arXiv HTML](https://arxiv.org/html/1507.05717v1)
- Limitations: without a lexicon it trails PhotoOCR and Jaderberg et al. on IC03 and IC13. Input must be height-normalized. Speeding it up is left as future work. — [arXiv HTML](https://arxiv.org/html/1507.05717v1)
- Plate-specific evidence: in Laroca et al.'s 12-model LPR comparison, CRNN had the second-lowest intra-dataset average (87.1%), ahead only of Multi-Task-LR at 85.9%. The top single model, ViTSTR-Base, averaged 92.4%. — [Laroca et al. 2023, arXiv HTML](https://arxiv.org/html/2309.04331v2)

**EasyOCR (JaidedAI) [repo README and API docs read]**
- Detector: "Detection execution uses the CRAFT algorithm" (pretrained CRAFT). An optional DBNet detector is selected with `detect_network='dbnet18'`. — [EasyOCR GitHub](https://github.com/JaidedAI/EasyOCR)
- Recognizer: "The recognition model is a CRNN." Its components are feature extraction (ResNet, and VGG), sequence labeling (LSTM), and decoding (CTC). The training pipeline is "a modified version of the deep-text-recognition-benchmark framework" (clovaai). It covers 80+ languages. Custom recognition training is documented in `custom_model.md`. — [EasyOCR GitHub](https://github.com/JaidedAI/EasyOCR)
- `readtext()` parameters relevant to plates:
  - `decoder` (default 'greedy'; also beam search and word beam search) and `beamWidth` (default 5).
  - `allowlist` and `blocklist` (`blocklist` is skipped when `allowlist` is set).
  - `min_size` (default 10; smaller text boxes are discarded).
  - `contrast_ths` (0.1) and `adjust_contrast` (0.5): low-contrast boxes are processed a second time.
  - `text_threshold` (0.7), `low_text` (0.4), `link_threshold` (0.4).
  - `canvas_size` (2560), `mag_ratio` (1; image magnification).
  - `rotation_info` (e.g. 90, 180, 270; keeps the best result).
  — [EasyOCR docs](https://www.jaided.ai/easyocr/documentation/)
- `recognize()` skips detection. It takes `decoder`, `beamWidth`, `allowlist`, `blocklist`, `detail`, `paragraph`, `contrast_ths`, `adjust_contrast`, `batch_size`, and `workers`. With no `horizontal_list`/`free_list`, "the whole image is treated as one text box." — [EasyOCR docs](https://www.jaided.ai/easyocr/documentation/)

### Inferences
- Our pipeline runs two detectors on each crop: YOLO finds the plate, then CRAFT runs again inside the crop. CRAFT will also pick up state names, slogans, registration stickers and frame text. Two options help:
  - Call `reader.recognize(crop, allowlist=...)` instead of `readtext` to skip CRAFT. This only works for single-line plates.
  - Keep `readtext` but choose the largest or tallest text box.
- `allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'` (optionally with '-' and space) is the cheapest accuracy gain. It removes lowercase and punctuation outputs.
- CRNN works on a 32-px-high strip. A plate crop that is only ~15-20 px tall gets upscaled anyway, so upscaling before EasyOCR mainly affects the CRAFT detection step and `min_size` filtering. For tiny crops, use `mag_ratio` or a manual resize to about 2-3x.
- What it means for our project:
  - Treat EasyOCR as a general scene-text baseline. In the plate literature, CRNN-family models trained on plates score in the high 80s for plate-level accuracy (Laroca), and EasyOCR's model is not plate-trained, so expect lower out of the box.
  - Use `allowlist`, `recognize()` on a tight crop, and beam search (`decoder='beamsearch'`) as low-effort improvements. Report results with and without them as an ablation.
  - For the camera project, the same CRAFT-plus-CRNN stack is a sensible general OCR default. EasyOCR also supports fine-tuning the recognizer with the deep-text-recognition-benchmark pipeline.

### Gaps
- I found no paper reporting EasyOCR's plate-level accuracy on a standard US plate benchmark.
- The EasyOCR README does not say which backbone (ResNet or VGG) the default English model uses ('english_g2'), and I did not verify it.

---

## Q2. LPRNet (Zherzdev & Gruzdev 2018)

### Takeaway
LPRNet is a lightweight, RNN-free, segmentation-free CNN for plate recognition. It reports up to 95% accuracy on Chinese plates at 3 ms per plate on a GTX 1080 and 1.3 ms per plate on an i7-6700K CPU. It is the standard "small dedicated plate reader" baseline.

### Cited Findings
**Paper: Zherzdev, S., Gruzdev, A. "LPRNet: License Plate Recognition via Deep Neural Networks." arXiv:1806.10447 (2018). [ABS]**
- Problem: end-to-end ALPR "without preliminary character segmentation". It claims to be "the first real-time License Plate Recognition system that does not use RNNs." — [arXiv](https://arxiv.org/abs/1806.10447)
- Method: a "lightweight Convolutional Neural Network" trained end-to-end. — [arXiv](https://arxiv.org/abs/1806.10447)
- Results: "recognition accuracy up to 95% for Chinese license plates". Speed is 3 ms/plate on an nVIDIA GeForce GTX 1080 and 1.3 ms/plate on an Intel Core i7-6700K CPU. — [arXiv](https://arxiv.org/abs/1806.10447)
- Limitations visible from the abstract: it is evaluated on Chinese plates only (a private dataset, not named in the abstract), and "up to 95%" is an upper bound.

### Inferences
- What it means for our project:
  - LPRNet-style models (CTC over a CNN, roughly 94x24 input) are the usual choice for training a dedicated plate reader on small hardware. This fits the camera project if EasyOCR is too slow or inaccurate.
  - It needs plate-labeled training data, so it is only an option if the course dataset has plate text labels or synthetic plates are generated (see Q6).

### Gaps
- I did not read the full paper. The layer-level architecture (small basic block, global context embedding, CTC loss), parameter count, and dataset size are unverified here.

---

## Q3. Segmentation-free attention/transformer recognizers: PARSeq, TrOCR, and plate fine-tunes

### Takeaway
PARSeq (ECCV 2022) and TrOCR are strong general STR models. Plate-specific evidence comes from different datasets and is not directly comparable, but it consistently shows that fine-tuning on real plates matters more than the choice of architecture. One example is PARSeq at about 73% before and about 95.8% after fine-tuning on Indian truck plates. Transformer/attention models (TRBA, ViTSTR, STAR-Net) lead the Laroca benchmarks.

### Cited Findings
**PARSeq: Bautista, D., Atienza, R. "Scene Text Recognition with Permuted Autoregressive Sequence Models." ECCV 2022, arXiv:2207.06966. [ABS]**
- Method: it learns "an ensemble of internal AR LMs with shared weights using Permutation Language Modeling." It unifies context-free non-autoregressive inference, context-aware AR inference, and iterative refinement. — [arXiv](https://arxiv.org/abs/2207.06966)
- Results: 91.9% average accuracy on STR benchmarks when trained on synthetic data, and 96.0% when trained on real data. It claims to be optimal on accuracy vs. parameters, FLOPs and latency. — [arXiv](https://arxiv.org/abs/2207.06966)

**TrOCR: Li, M. et al. "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models." arXiv:2109.10282 (v5, Sep 2022). [ABS]**
- Pre-trained image Transformer encoder plus text Transformer decoder doing wordpiece-level generation. It needs no external language model. It is pre-trained on large synthetic data and fine-tuned on labeled data, and claims SOTA on printed, handwritten and scene text. — [arXiv](https://arxiv.org/abs/2109.10282)

**Plate fine-tunes (all from search snippets, not full reads; datasets and metrics differ):**
- Indian commercial-truck plates (arXiv 2211.13194): PARSeq fine-tuned on real plates reached about 95.8% full-plate validation accuracy on 239 images, against about 73% for the same architecture trained only on scene text. — [arXiv 2211.13194](https://arxiv.org/pdf/2211.13194) [snippet only]
- UFPR-VeSV (Lima, Laroca, Menotti et al., JBCS 2026, arXiv 2604.05271): the search snippet reports ParSeq-Tiny at 98.0 (±0.4) LP-level accuracy averaged over 10 splits, against 93.8 for GP-ALPR. The abstract only says "two OCR models" were used, so these numbers are unverified. The dataset has 24,945 images of 16,297 vehicles and includes nighttime infrared images. — [arXiv 2604.05271](https://arxiv.org/abs/2604.05271)
- A YOLOv8s + PARSeq baseline reported 92.1% sequence accuracy (the snippet attributes it to arXiv 2611.11289; not verified). — [arXiv 2611.11289](https://arxiv.org/pdf/2611.11289) [snippet only]
- TrOCR: one study found fine-tuned TrOCR "consistently fails" on future plates starting with a new letter ('G'), showing poor generalization to unseen plate syntax. A community Hugging Face TrOCR fine-tune reports CER 0.0368 on a Kaggle plate set (character error rate, not plate accuracy). — [HF model card](https://huggingface.co/DunnBC22/trocr-base-printed_license_plates_ocr) [snippet only]
- VLMs: VehiclePaliGemma (fine-tuned PaliGemma) reaches 87.6% on a challenging Malaysian plate dataset at about 7 FPS on an A100-80GB. It was compared against GPT-4o, Gemini 1.5, Llama 3.2, Claude 3.5 Sonnet, LLaVA, VILA and moondream2. — [arXiv 2412.14197](https://arxiv.org/abs/2412.14197). A search snippet of the same paper says EasyOCR read 87/258 plates, Tesseract 97/258 and KerasOCR 107/258 on that dataset. — [arXiv 2412.14197 PDF](https://arxiv.org/pdf/2412.14197) [snippet only; PDF too large to fetch]
- TransLPRNet (arXiv 2507.17335) is a lite vision-language network for single- and dual-line Chinese plates. — [arXiv 2507.17335](https://arxiv.org/pdf/2507.17335) [title only]

### Inferences
- An attention or autoregressive decoder (PARSeq, TRBA) learns an implicit language model of plate syntax. That helps on known formats but can hurt on unseen formats, as in the TrOCR 'G' result. US plates vary widely by state, which makes this risk real.
- What it means for our project:
  - If time allows, fine-tuning PARSeq (small/tiny) on our plate crops is the most promising upgrade over EasyOCR. Cite the ~73% to ~95.8% jump as motivation, noting it comes from a different domain.
  - Off-the-shelf EasyOCR/Tesseract did poorly on hard Malaysian plates (roughly one-third read correctly), so report EasyOCR honestly and do not overclaim.
  - VLMs are an interesting but heavy option. They are better suited as a comparison point than for a real-time camera.

### Gaps
- The PARSeq and TrOCR full papers were not read, so parameter counts, latency and per-benchmark numbers are missing.
- I found no peer-reviewed head-to-head of PARSeq vs. TrOCR vs. EasyOCR on one plate dataset.
- The numbers above for 2211.13194, 2604.05271 and 2611.11289 are from search snippets and should be verified before citing.

---

## Q4. ALPR-specific recognizer comparisons (Laroca et al.) and off-the-shelf vs. plate-trained

### Takeaway
Across many public datasets, plate-trained attention models perform best: ViTSTR-Base, STAR-Net and TRBA in 2023, and TRBA and STAR-Net at 97.9% with synthetic data in 2026. Fusing 4-6 models lifts averages by about 5 points, and cross-dataset performance drops noticeably. Datasets carry identifiable "signatures" (about 95% dataset-ID accuracy), so within-dataset scores overstate real-world accuracy. Laroca's group does not benchmark EasyOCR, PaddleOCR or Tesseract directly. The evidence on those engines comes from other papers and is weaker.

### Cited Findings
**Laroca, R., Zanlorensi, L. A., Estevam, V., Minetto, R., Menotti, D. "Leveraging Model Fusion for Improved License Plate Recognition." CIARP 2023 (LNCS, DOI 10.1007/978-3-031-49249-5_5), arXiv:2309.04331. [FULL for results tables]**
- 12 models: RARE, R2AM, STAR-Net, CRNN, GRCNN, Holistic-CNN, Multi-Task-LR, Rosetta, TRBA, CR-NET, Fast-OCR, ViTSTR-Base. — [arXiv HTML](https://arxiv.org/html/2309.04331v2)
- Datasets:
  - Intra-dataset: Caltech Cars, EnglishLP, UCSD-Stills, ChineseLP, AOLP, SSIG-SegPlate, UFPR-ALPR, RodoSol-ALPR.
  - Cross-dataset (test only): OpenALPR-EU, PKU, CD-HARD, CLPD.
  — [arXiv HTML](https://arxiv.org/html/2309.04331v2)
- Intra-dataset averages: ViTSTR-Base 92.4%, STAR-Net 92.2%, TRBA 91.1%, CR-NET 90.8%, RARE 90.7%, Fast-OCR 90.2%, Holistic-CNN 89.4%, Rosetta 89.4%, GRCNN 88.2%, R2AM 87.4%, CRNN 87.1%, Multi-Task-LR 85.9%. ViTSTR-Base was not the best on 5 of the 8 datasets. — [arXiv HTML](https://arxiv.org/html/2309.04331v2)
- Fusion: majority vote with highest-confidence tiebreak over the top 8 models reached 97.6% (up from 92.4%). The cross-dataset best single model averaged 87.6%, and fusion exceeded 90%. — [arXiv HTML](https://arxiv.org/html/2309.04331v2)
- Recommendation: "an effective strategy is to combine 4-6 models". Fusion "reduces considerably the likelihood of obtaining subpar performance". — [arXiv abs](https://arxiv.org/abs/2309.04331)
- Sequence-level majority vote slightly beat per-character-position voting, because one model predicting an extra or missing character shifts the positions. Scoring is at plate level: one wrong character makes the plate wrong. — [arXiv HTML](https://arxiv.org/html/2309.04331v2)

**Laroca, R., Estevam, V., Moreira, G. J. P., Minetto, R., Menotti, D. "Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion: A Comprehensive Evaluation." IET Intelligent Transport Systems (DOI 10.1049/itr2.70086), arXiv:2601.07671 (Jan 2026). [FULL, about 96% of text read]**
- 16 recognizers:
  - PyTorch: R2AM, RARE, STAR-Net, CRNN, GRCNN, Rosetta, TRBA, ViTSTR-Base/Small/Tiny.
  - Keras: Holistic-CNN, Multi-Task, Multi-Task-LR, CNNG.
  - Darknet: CR-NET, Fast-OCR.
  - 12 datasets: the same 8 intra-dataset and 4 cross-dataset sets as above.
  — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Best models, intra-dataset average with rectified plates: STAR-Net and TRBA both 97.9%, CNNG 96.9%. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Cross-dataset averages: TRBA 92.9% (OpenALPR-EU 99.1, PKU 99.4, CD-HARD 76.9, CLPD 96.2), RARE 91.4%, STAR-Net 90.7%, Fast-OCR 90.2%. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- End-to-end vs. commercial systems (8-dataset average): TRBA + synthetic data 97.9%, OpenALPR 92.6%, Sighthound 83.7%. On RodoSol-ALPR, which includes two-row motorcycle plates in Brazil (from my own knowledge, not from this paper), Sighthound scored 57.0% and OpenALPR 69.3%. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Speed: TRBA 59 FPS, STAR-Net 141 FPS (same 97.9%), Fast-OCR 330 FPS, Multi-Task 427 FPS, CNNG 479 FPS. The multi-task models drop substantially in cross-dataset tests. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Rectification: the average over models rose from 84.5% unrectified to 88.1% rectified (real data only), and from 94.9% to 96.4% with all synthetic data. Results are reported without rule-based post-processing. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)

**Laroca, R., Santos, M., Estevam, V., Luz, E., Menotti, D. "A First Look at Dataset Bias in License Plate Recognition." SIBGRAPI 2022 (DOI 10.1109/SIBGRAPI55357.2022.9991768), arXiv:2208.10657. [FULL via ar5iv]**
- A lightweight classifier identified the source dataset of a plate image with 95.2% accuracy for 4 Brazilian datasets (RodoSol-ALPR, SSIG-SegPlate, UFOP, UFPR-ALPR) and 95.9% for 4 Chinese datasets (CCPD subset, ChineseLP, PKU, PlatesMania-CN). Chance is 25%. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2208.10657)
- Recommendation: evaluate LPR in cross-dataset setups. Bias sources include camera setup, compression and corner annotation. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2208.10657)

**Off-the-shelf OCR engines on plates (non-Laroca, weaker evidence):**
- Malaysian complex plates: EasyOCR read 87/258 plates, Tesseract 97/258 and KerasOCR 107/258. — [arXiv 2412.14197](https://arxiv.org/pdf/2412.14197) [snippet only]
- Zenbo Patrol robot: EasyOCR took about 0.39 s per plate vs. about 0.70 s for Tesseract, and was more robust to preprocessing choices. — [arXiv 2510.04190](https://arxiv.org/pdf/2510.04190) [snippet only]
- Benchmarking ALPR algorithms (Velarde & Velarde): Tesseract was not trained on real plates and reached 93% only on synthetic plates after preprocessing. — [arXiv 2203.14298](https://arxiv.org/pdf/2203.14298.pdf) [snippet only]

### Inferences
- Plate-trained attention recognizers beat general OCR by a wide margin. Even commercial ALPR systems lose to them on unfamiliar layouts (RodoSol). EasyOCR, a general CRNN not trained on plates, should be expected to fall clearly below the plate-trained ~87-98% range.
- What it means for our project:
  - Frame EasyOCR results as an "off-the-shelf baseline". If US plates come from one source dataset, add a cross-source test (e.g. a second test set) because of dataset bias. The repo already has "second test sets", which fits Laroca's recommendation.
  - A cheap fusion experiment is possible: majority-vote EasyOCR with a second engine (PaddleOCR or Tesseract) and/or EasyOCR on 2-3 preprocessed versions of the crop. This follows the Laroca fusion result.
  - Report plate-level exact-match accuracy as the main metric, with CER as a secondary one, as these papers do.

### Gaps
- I found no Laroca paper that directly benchmarks EasyOCR, PaddleOCR or Tesseract. There is also no head-to-head of PaddleOCR vs. EasyOCR on a plate dataset from a primary source.
- The cross-dataset per-model table in the 2023 fusion paper was garbled, so only the 87.6% and ">90%" figures are reliable.

---

## Q5. Practical preprocessing and post-processing: upscaling, rectification, two-line plates, character confusions, format regex

### Takeaway
The strongest primary evidence is for rectification (+3.6 points average in Laroca 2026, real data only). Laroca's 2026 numbers exclude rule-based post-processing, which suggests a further possible gain. Two-line plates need special handling: commercial systems fall to 57-69% on a dataset with many of them. Evidence on generic image filters (CLAHE, bilateral) is weak.

### Cited Findings
- Rectification (warping the plate to frontal using its 4 corners) raised the average recognition rate across models from 84.5% to 88.1% with real data only, and from 94.9% to 96.4% with real plus all synthetic data. CDCC-NET had the best corner detection (LP-NME 0.0147). — [Laroca et al. 2026](https://arxiv.org/html/2601.07671v1)
- Two-row plates: the fusion paper notes "certain datasets encompass LPs with two rows of characters" but does not analyze them separately. — [Laroca et al. 2023](https://arxiv.org/html/2309.04331v2). Commercial systems scored 57.0% (Sighthound) and 69.3% (OpenALPR) on RodoSol-ALPR. — [Laroca et al. 2026](https://arxiv.org/html/2601.07671v1)
- Dual-line plates are explicitly targeted by TransLPRNet (single/dual-line Chinese plates). — [arXiv 2507.17335](https://arxiv.org/pdf/2507.17335) [title only]
- Preprocessing study (Tavares 2024, arXiv 2410.13622): it compares grayscale, CLAHE in RGB and bilateral filtering, individually and combined, on a Brazilian plate dataset. The abstract does not report which works best. — [arXiv](https://arxiv.org/abs/2410.13622) [ABS]
- EasyOCR built-in levers:
  - `mag_ratio` (magnification).
  - `contrast_ths`/`adjust_contrast` (automatic second pass on low-contrast boxes).
  - `min_size` (drops small boxes).
  - `rotation_info`.
  - `allowlist`.
  — [EasyOCR docs](https://www.jaided.ai/easyocr/documentation/)
- Generalization to unseen syntax: fine-tuned TrOCR failed on plates starting with an unseen letter. — [HF/search snippet](https://huggingface.co/DunnBC22/trocr-base-printed_license_plates_ocr) [snippet only; original paper not identified]

### Inferences
(These are engineering recommendations, not cited results.)
- Upscaling: EasyOCR's CRAFT drops boxes below `min_size=10` px and works best on text roughly 10+ px high. Upscale small YOLO crops, for example to about 64-100 px plate height with cubic interpolation, or set `mag_ratio=2`. Also pad the crop by a few pixels so YOLO boxes do not clip edge characters.
- Rectification: a full corner detector is overkill for a course project. A cheaper option is deskewing via `minAreaRect` on the binarized plate, or simply using a tighter YOLO box.
- Two-line plates (common on US motorcycle and some vanity or commercial plates): `readtext` returns multiple boxes. Sort them by y and then x, and concatenate. Plain `recognize()` on the whole crop will garble stacked text.
- Character confusions (0/O, 1/I, 8/B, 5/S, 2/Z): US plates mostly avoid O/I/Q in some states but not all, so global substitution is unsafe. Apply position- or format-aware substitution only when a state-specific format is known. The project's state classifier makes this feasible: classify the state, then apply that state's regex and confusion map.
- Use EasyOCR's per-box confidence to reject low-confidence reads, or to trigger a second pass (different preprocessing or `decoder='beamsearch'`) and vote.
- Ignore small text (state names, slogans, registration stickers) by keeping the box with the largest height.
- For the camera project, temporal voting across consecutive frames is a cheap form of model fusion in the spirit of Laroca's 2023 results.

### Gaps
- I found no primary-source quantitative study of upscaling factor vs. OCR accuracy on plates.
- I found no primary-source study of US-specific plate format post-processing.
- I found no quantitative study of 0/O-style confusion correction for EasyOCR.
- The Tavares 2024 best-preprocessing result was not available from the abstract.

---

## Q6. Synthetic plate generation for training recognizers

### Takeaway
Synthetic data clearly helps plate recognizers, mainly when real data is scarce or layouts are rare. Laroca 2026 combines templates, character permutation and pix2pix GAN images, raising the multi-model average from 84.5% to 94.9% (unrectified). Diffusion-generated plates gave a smaller reported gain of +3% on Ukrainian plates.

### Cited Findings
**Laroca et al. 2026 (IET ITS, arXiv 2601.07671) [FULL]**
- Methods:
  - Templates: 100k images rendered onto blank plate templates.
  - Character permutation: 300k images (needs manual per-character boxes).
  - pix2pix GAN: over 1M generated, filtered with Fast-OCR to the top 50k per layout across 6 layouts (300k).
  — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Intra-dataset averages over models (unrectified / rectified):
  - Real only: 84.5 / 88.1.
  - Real + permutation: 91.4 / 93.6.
  - Real + templates: 92.5 / 94.7.
  - Real + GAN: 93.2 / 95.2.
  - Real + all three: 94.9 / 96.4.
  - Templates alone scored well under 50%.
  — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Low-data regime: with 10% of real data, STAR-Net went from 1.3% to 94.6% and TRBA from 0.9% to 94.5% when synthetic data was added. — [arXiv HTML](https://arxiv.org/html/2601.07671v1)
- Limitations:
  - Templates and pix2pix cannot produce layouts absent from training.
  - Permutation needs non-intersecting manual character boxes, which is hard for tilted plates.
  - pix2pix blurs Chinese characters.
  — [arXiv HTML](https://arxiv.org/html/2601.07671v1)

**Shpir, M., Shvai, N., Nakib, A. "License Plate Images Generation with Diffusion Models." Frontiers in AI and Applications vol. 392 (ECAI 2024), pp. 4594-4601, DOI 10.3233/FAIA241053; arXiv:2501.03374. [ABS]**
- Diffusion model trained on a Ukrainian plate dataset. 1,000 synthetic images were analyzed and a 10,000-image synthetic dataset was released. Adding pseudolabeled synthetic data improved LPR accuracy by 3% over the baseline. The paper notes an initial gap between models trained on real and on synthetic data. — [arXiv](https://arxiv.org/abs/2501.03374)

### Inferences
- What it means for our project:
  - To train or fine-tune a recognizer (EasyOCR custom model, PARSeq or LPRNet), the cheapest synthetic route is template rendering. Draw random strings in a plate-like font onto US-style plate backgrounds, then add blur, perspective, noise and JPEG artifacts. EasyOCR's own pipeline credits TextRecognitionDataGenerator for this kind of data.
  - Templates alone score poorly (<50% in Laroca 2026). Always mix synthetic data with real crops.
  - GAN or diffusion generation is likely beyond course-project scope. It is worth citing as related work, with the +3% (diffusion) and +8.7 to 10.4 points (combined synthetic) figures in their dataset contexts.

### Gaps
- No US-plate-specific synthetic generation study was identified.
- I did not read the full diffusion paper. Absolute accuracies, the recognizer used and the FID/quality metrics are missing.
