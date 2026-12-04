# US License Plate State (Jurisdiction) Identification, US ALPR Challenges, and Data Augmentation for Plate Models

Project context: we fine-tune ImageNet-pretrained CNNs (ResNet / EfficientNet / MobileNet) to classify the issuing state or territory of a cropped plate. There are 56 classes, trained on Kaggle "gpiosenka/us-license-plates-image-classification" (224x128 crops). We test on a second Kaggle dataset, tolgadincer/us-license-plates. In the full pipeline, a YOLO detector supplies the plate crops.

Source-quality labels: **[Primary-peer]** peer-reviewed paper, **[Primary-preprint]** arXiv preprint, **[Patent]**, **[Dataset card]**, **[Informal]** (blog, vendor marketing, Kaggle notebook), **[Snippet-only]** (seen only in a search-engine summary, full text not verified).

---

## Q1. Academic and industry work on identifying the US state or jurisdiction of a plate

### Takeaway
Little published work treats US state identification as a standalone task. Most of it is in patents, for example the Xerox/Conduent tolling patents, which combine OCR font cues, plate-syntax rules and character-level classifiers. There are also a few 2026 preprints that cascade OCR of the state name, color/design matching and a small CNN (MobileNetV3-Small) over 51 classes. Multinational work such as Laroca et al. classifies *layout/region* (American vs Brazilian vs European ...), not the individual US state. Reported state-ID figures: about 94.7% for one 2026 cascade, and 2.6–6.5% error rates in a Xerox patent. None of these use our Kaggle datasets, so the figures are not directly comparable to ours.

### Cited Findings

**Laroca et al., "An Efficient and Layout-Independent ALPR System Based on the YOLO Detector" [Primary-peer]**
- Citation: Laroca, R., Zanlorensi, L. A., Gonçalves, G. R., Todt, E., Schwartz, W. R., Menotti, D. *IET Intelligent Transport Systems* 15(4):483–503, 2021; arXiv:1909.01754. — [arXiv](https://arxiv.org/abs/1909.01754)
- Problem and method: one YOLO-based network does both plate detection and *layout classification*. The layout result then drives post-processing rules for character recognition. — [arXiv abstract](https://arxiv.org/abs/1909.01754)
- The layout classes are American, Brazilian, Chinese, European and Taiwanese. Plates classified with confidence below 0.75 are labelled "undefined layout" and handled by a generic approach. — [arXiv HTML](https://arxiv.org/html/1909.01754)
- Character-count limits by layout: American 4–7, Brazilian 7, Chinese 6, European 5–8, Taiwanese 5–6. Digit/letter swaps (B↔8, I↔1) are applied only to the fixed-position Brazilian and Chinese formats. — [arXiv HTML](https://arxiv.org/html/1909.01754)
- Data: eight public datasets from five regions. The authors manually labelled 38,351 bounding boxes on 6,239 images and released the labels. Average end-to-end recognition rate is 96.9%. — [arXiv abstract](https://arxiv.org/abs/1909.01754)
- US datasets: Caltech Cars (126 images, 46 test) scored 98.7 ± 1.2%, vs OpenALPR 99.1 ± 1.2% and Sighthound 95.7 ± 2.7%. UCSD-Stills (291 images) scored 98.0 ± 1.4%, vs 98.3% for both OpenALPR and Sighthound. — [arXiv HTML](https://arxiv.org/html/1909.01754)
- Limitation for us: "American" is one layout class. The paper does not distinguish between US states.

**Reddy & Liu, "Physics-Grounded Monocular Vehicle Distance Estimation Using Standardized License Plate Typography" [Primary-preprint]**
- Citation: Manognya Lokesh Reddy, Zheng Liu, arXiv:2604.12239, v1 14 Apr 2026, v3 2 Jul 2026. — [arXiv](https://arxiv.org/abs/2604.12239)
- Problem: the issuing state sets the legal character height, and distance estimation depends on that height, so a wrong state biases every distance estimate. The paper cites "up to 10.6%" ranging error for Michigan plates. — [arXiv HTML](https://arxiv.org/html/2604.12239)
- Method: a three-stage state-ID engine over "127 plate designs for all 51 jurisdictions":
  1. EasyOCR (with Tesseract 5 fallback) reads the top 28% and bottom 22% strips and matches the text against more than 90 stored textual markers. It stops early when confidence is about 0.6 or higher.
  2. Multi-design HSV color scoring. A margin below about 0.15 flags a confusion pair.
  3. A MobileNetV3-Small classifier: 2.5M parameters, 128×256 input, softmax over 51 classes (50 states + DC).

  Stage 2 and Stage 3 scores are fused with weights 0.6 and 0.4. — [arXiv HTML](https://arxiv.org/html/2604.12239)
- Stage 3 training recipe: backbone frozen for 5 epochs at learning rate 1e-3, then full fine-tuning for 45 epochs with cosine decay from 1e-4. Augmentation is ±10° rotation, ±0.3 brightness, color jitter and random erasing. — [arXiv HTML](https://arxiv.org/html/2604.12239)
- Reports "94.7% state identification accuracy" overall. — [arXiv HTML](https://arxiv.org/html/2604.12239)
- Limitations: the training data for the CNN stage is not described in the part I read. Per-stage accuracy figures were not found in the first ~100k characters. The paper notes multiple active designs per state (Michigan has three), down-weighting of specialty and vintage designs, and a North Carolina vs Ohio confusion pair. — [arXiv HTML](https://arxiv.org/html/2604.12239)
- Companion preprint: arXiv:2607.00319, "Typography-Based Monocular Distance Estimation for ADAS", appears to describe the same cascade (state-text OCR, then color cues, then MobileNetV3-Small over 51 states on the "hard residue"). **[Snippet-only]** — [arXiv PDF](https://arxiv.org/pdf/2607.00319)

**Xerox/Conduent patent US9082037B2, "Method and system for automatically determining the issuing state of a license plate" [Patent]**
- Inventors: A. M. Burry and V. Kozitsky. Filed 22 May 2013, granted 14 Jul 2015. Assignee Xerox, now Conduent. — [Google Patents](https://patents.google.com/patent/US9082037B2/en)
- Method:
  - Several OCR engines run in parallel, each tuned to one state's font. A "font-based" state estimate comes from per-character confidences, by mean or by voting.
  - A "syntax-based" estimate comes from the character layout and sequence.
  - The two are fused with a Bayesian posterior whose priors are learned from labelled data.

  — [Google Patents](https://patents.google.com/patent/US9082037B2/en)
- Results are shown only as graphs. The text quantifies about a 15% yield improvement in state identification, and cites 99.5% as a typical accuracy requirement in transportation-agency proposals. — [Google Patents](https://patents.google.com/patent/US9082037B2/en)

**Xerox/Conduent patent US9405985B1, "Leveraging character-by-character image classifiers to improve license plate state identification" [Patent]**
- Inventors: Burry and Kozitsky. Filed 17 Mar 2015, granted 2 Aug 2016. — [Google Patents](https://patents.google.com/patent/US9405985B1/en)
- Method:
  - Run the standard "mask + starting character" (MSC) state ID first.
  - For difficult format collisions, pick the character that best discriminates between the candidate states.
  - Run a HOG+SVM character-by-character (CBC) font classifier on that character, scaled to 50×25 px.

  — [Google Patents](https://patents.google.com/patent/US9405985B1/en)
- Numbers: 5,000 plate images from a New Hampshire tolling site. When the plate code is read correctly, the state-ID error rate falls from 6.47% (baseline) to 5.19% / 4.52% / 2.64% for CBC with 2 / 3 / 4 masks. The patent also reports about a 1% accuracy gain at the high end and almost a 20% yield gain at 98% accuracy. MSC alone already reaches 99%+ for many formats and states. — [Google Patents](https://patents.google.com/patent/US9405985B1/en)

**Angara, N. S. S., "Automatic License Plate Recognition Using Deep Learning Techniques" [Primary, MS thesis]**
- University of Texas at Tyler, Electrical Engineering Theses Paper 30, Dec 2015. It applies deep learning to read both the plate number and the state on US plates. It states that existing ALPR systems "do little for the state recognition problem". — [UT Tyler ScholarWorks](https://scholarworks.uttyler.edu/ee_grad/30)
- Dataset size, number of states and accuracy are not on the landing page.

**Commercial systems (OpenALPR / Rekor)**
- Rekor's marketing describes "industry-leading" read accuracy but gives no published per-state or region accuracy figures. **[Informal]** — [SoftwareOne product page](https://platform.softwareone.com/product/openalpr/PCP-2979-2852)
- A 2017 competitor paper (arXiv:1703.07330) reportedly measured OpenALPR on USA data at about 78.36% (open source) and 84.64% (cloud) recognition accuracy. These are plate-string figures, not state figures. **[Snippet-only]** — [arXiv 1703.07330](https://arxiv.org/pdf/1703.07330)

### Inferences
- The industry pattern is a cascade: read the state name or slogan if legible, then use the plate's syntax (character format), then appearance and font, then fuse them. A pure image CNN, as in our project, corresponds to the "appearance" stage only. It is a reasonable course-project scope, but real systems also use OCR text and syntax priors.
- Laroca's design suggests a natural pipeline extension for us: add a coarse "layout/region" head to the YOLO detector, and leave the fine 56-way state classification to the second-stage CNN.
- The 2026 preprint's recipe (freeze 5 epochs, then full fine-tuning with cosine learning rate; rotation, brightness and random erasing, no flips) is a ready-made, citable baseline for our training setup.

### Gaps
- I could not open the official Rekor/OpenALPR documentation of their "region"/state output, or any published per-state accuracy from a commercial vendor.
- Angara (2015) and arXiv:2607.00319 were not read in full, so they give no numbers.
- I found no peer-reviewed paper that benchmarks 50-state classification on a public dataset.

---

## Q2. Why US plates are hard to attribute to a state

### Takeaway
Each state issues many designs: standard, specialty/vanity and legacy plates. Different states share character formats, for example NY and PA both use LLL-NNNN. Fonts vary, and the state name is often small, script-styled or hidden by plate frames. Blur and low contrast make it worse. This is why patents fall back on font classifiers and why the 2026 preprint catalogs 127 designs for 51 jurisdictions.

### Cited Findings
- Frames often cover the state name or motto, blur and low contrast hurt legibility, and fonts differ between states. MSC-based state ID degrades as valid formats overlap. NY and PA both issue three letters plus four digits, and NY plates now start with "G". — [US9405985B1](https://patents.google.com/patent/US9405985B1/en)
- Many states use specially designed fonts, while ALPR engines handle only a predetermined set. Neighbouring states share layouts and valid sequences, for example NY/PA LLL-NNNN beginning with F or G. — [US9082037B2](https://patents.google.com/patent/US9082037B2/en)
- A tolling ALPR engine is typically trained to support the home state plus about five or six surrounding states. As states issue more plates, there is less separation between their valid sequences. **[Snippet-only, patent text summarized by search engine]** — [USPTO 9082037](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9082037)
- The 2026 preprint uses 127 designs for 51 jurisdictions. Michigan has three active designs. Specialty and vintage designs are down-weighted, and NC vs OH is named as a confusion pair. — [arXiv:2604.12239 HTML](https://arxiv.org/html/2604.12239)
- A competitor vendor notes that each US state has distinct designs, fonts, colors and templates. **[Informal, vendor]** — [Plate Recognizer, ALPR for USA](https://platerecognizer.com/alpr-for-usa/)

### Inferences
- Intra-class variation within one state can be larger than inter-class variation between states. Some specialty plates share sponsor artwork across several states. Expect most confusions between states with similar color schemes (e.g. white background, blue or red text).
- The tolgadincer test set is sourced from Wikipedia and plateshack.com and includes plates going back to the early 1900s (see Q3). It will therefore contain historic designs that may not appear in gpiosenka training data. Treat it as a design-shift test, not an i.i.d. test.

### Gaps
- I found no published per-state confusion matrix from a commercial vendor, and no figure for how many active plate designs exist per state.

---

## Q3. Our datasets and results others report on them

### Takeaway
The gpiosenka dataset is a CC0 set of 56 classes (50 states, DC and 5 territories) at 128×224×3. The creator removed duplicates and states that the plate fills at least 90% of each image, but gives no accuracy figures. I could not retrieve any Kaggle notebook's reported accuracy, so I am not reporting the "~95%+" claim.

### Cited Findings
- **gpiosenka "US License Plates: Image Classification"** [Dataset card]:
  - 56 classes (50 states + DC + 5 territories); images are 128×224×3 JPG; train/valid/test directories plus a CSV for custom splits.
  - All images are "originals", not augmented. Duplicates were removed with the creator's tool. Crops are such that the plate fills at least 90% of pixels, and the creator says this should allow high accuracy even with simple models.
  - CC0 licence, version 3 dated 19 Jul 2023, about 382 MB. The image count is not stated in the description.

  — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/gpiosenka/us-license-plates-image-classification); [Kaggle page](https://www.kaggle.com/datasets/gpiosenka/us-license-plates-image-classification)
- **tolgadincer "US License Plates"** [Dataset card]: covers 50 states + DC (51 classes). Images are sourced from Wikipedia and plateshack.com, including plates from the early 1900s. CC BY-SA 4.0, version 7 dated 5 Nov 2021, about 3.1 GB. — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/tolgadincer/us-license-plates)
- A student course report (UCLA CS145 style) using a Kaggle US plate dataset with 3,279 images across 50 states + DC reportedly got 80% test accuracy with a CNN and over 85% with another model. The data credit goes to a "Tolga" notebook. **[Informal, Snippet-only]**: I could not parse the PDF myself. — [dylanphe ml_report.pdf](https://dylanphe.github.io/ml_report.pdf); code at [GitHub](https://github.com/dylanphe/auto-plate-detector)
- Laroca et al. show that near-duplicates (different images of the same plate) across train and test splits in popular LPR datasets inflate results. Under duplicate-free splits, recognition rates "dropped substantially" and model rankings changed. **[Primary-peer, IJCNN 2023]** — [arXiv:2304.04653](https://arxiv.org/abs/2304.04653)

### Inferences
- Class mismatch: gpiosenka has 56 classes and tolgadincer has 51. Evaluate on the 51 shared classes, and mask out or report separately the 5 territory logits. Note also that gpiosenka's description mentions splits "for the 50 states", so check whether the territory classes appear in every split.
- Possible overlap: both datasets could draw from the same web sources (Wikipedia, plate-collector sites). Check for near-duplicates across them, for example with perceptual hashing, before calling the second set "independent". Laroca 2023 shows this matters.
- The gpiosenka crops are tight and clean, while YOLO crops from real scenes have margins, perspective, blur and occlusion. Expect a significant accuracy drop on the in-pipeline crops.

### Gaps
- No verifiable Kaggle notebook accuracy figures were retrieved, because Kaggle pages render with JavaScript and search found none. If the project cites "EfficientNet ~95%+", the team should open specific notebooks and quote them as **informal**.
- The exact image counts per split for both datasets were not stated in the metadata I could access.

---

## Q4. Fine-tuning best practices for small image-classification datasets

### Takeaway
Stronger ImageNet backbones generally transfer better when fine-tuned (r = 0.96). Regularizers such as label smoothing can make *frozen* features transfer worse, but they help calibration and generalization when training the final model. A two-phase schedule (train the head with the backbone frozen, then fine-tune everything at a lower learning rate with cosine decay) and text-preserving augmentation (no horizontal flips) are well supported.

### Cited Findings
- Kornblith, Shlens & Le, "Do Better ImageNet Models Transfer Better?", CVPR 2019, arXiv:1805.08974:
  - Across 16 networks and 12 datasets, ImageNet accuracy correlates with transfer accuracy at r = 0.99 for fixed features and r = 0.96 for fine-tuning.
  - Common regularizers slightly raise ImageNet accuracy but give penultimate features that transfer worse.
  - On two small fine-grained datasets, ImageNet pretraining gave minimal benefit.

  — [arXiv](https://arxiv.org/abs/1805.08974)
- Müller, Kornblith & Hinton, "When Does Label Smoothing Help?", NeurIPS 2019, arXiv:1906.02629. Label smoothing improves generalization, learning speed and calibration, and makes penultimate representations of each class form tight clusters. A teacher trained with label smoothing is a worse teacher for knowledge distillation, because inter-class similarity information is erased. — [arXiv](https://arxiv.org/abs/1906.02629)
- Applied example for plate-state classification:
  - Recipe: freeze the backbone for 5 epochs at learning rate 1e-3, then fine-tune fully for 45 epochs with cosine decay from 1e-4.
  - Augmentation: ±10° rotation, ±0.3 brightness, color jitter, random erasing.
  - Model: MobileNetV3-Small at 128×256.

  — [arXiv:2604.12239 HTML](https://arxiv.org/html/2604.12239)
- Laroca et al. do not use horizontal flipping for plate detection or layout classification. They also disabled color augmentation for those tasks, which "eliminated over half of the layout errors". They do use brightness in [0.85, 1.15], rotation of ±5°, random crop and rescale, and negative images. — [arXiv:1909.01754 HTML](https://arxiv.org/html/1909.01754)

### Inferences
- **No horizontal flips.** Mirrored text and logos create plates that do not exist.
- **Use color augmentation with care.** Color is a primary state cue: the 2026 preprint has an entire HSV stage for it, and Laroca saw layout errors fall when color augmentation was removed. Hue shifts in particular can turn one state's palette into another's. Prefer brightness and contrast changes over hue changes.
- Kornblith's finding suggests EfficientNet or ResNet-50 should beat MobileNet when fine-tuned. The project can test this. The "fine-grained, small dataset" caveat means pretraining gains may be smaller than expected.
- If we use label smoothing (e.g. 0.1), do not use that model as a distillation teacher (Müller et al.). Report calibration, e.g. ECE, alongside accuracy.
- Domain gap: catalog and Wikipedia images (tolgadincer) and tight Kaggle crops differ from YOLO crops. Simulate camera conditions in augmentation: perspective, motion blur, JPEG compression, scale jitter and margin padding around the plate.

### Gaps
- No primary source was retrieved that directly compares frozen vs full fine-tuning on a plate-state task. The PyTorch/torchvision fine-tuning tutorials were not fetched in this pass.

---

## Q5. Data augmentation and synthetic data for plates (detector and classifier)

### Takeaway
For detectors, copy-paste and mosaic-style compositing are strong, simple augmentations. For plate recognition, synthetic plates (template rendering, character permutation, GANs and, recently, diffusion) consistently help when real data is scarce, and combining methods works best. For a state classifier, rendering synthetic plates per state from templates is the most targeted option, but it needs design templates.

### Cited Findings
- Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation", CVPR 2021, arXiv:2012.07177:
  - Pasting objects at random positions works; modelling visual context is unnecessary.
  - COCO results: 49.1 mask AP and 57.3 box AP, i.e. +0.6 mask AP and +1.5 box AP over the previous state of the art.
  - Gains are additive with self-training. On LVIS rare categories it beats the 2020 challenge winner by +3.6 mask AP.

  — [arXiv](https://arxiv.org/abs/2012.07177)
- Laroca et al., "Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion", *IET ITS* 19(1):e70086 (2025), arXiv:2601.07671:
  - Compares template-based generation, character permutation and a GAN across 16 OCR models and 12 datasets.
  - Each method helps and combining them is "synergistic". Heavy use of synthetic data substantially improves intra- and cross-dataset performance, even with "small fractions" of the real training data.

  — [arXiv](https://arxiv.org/abs/2601.07671)
- Shpir, Shvai & Nakib, "License Plate Images Generation with Diffusion Models", arXiv:2501.03374:
  - A diffusion model trained on Ukrainian plates.
  - Adding pseudo-labelled synthetic images improved recognition accuracy by about 3% over baseline; synthetic-only training showed a gap.
  - Released a 10,000-image synthetic set.

  **[Primary-preprint; numbers from search summary, not verified in full text]** — [arXiv HTML](https://arxiv.org/html/2501.03374v1)
- A June 2026 preprint reports that a class-balanced GAN generating rare provincial plate characters raised recognition of minor provincial plates from 78.2% to 91.5%. **[Snippet-only]** — [arXiv:2606.05785](https://arxiv.org/html/2606.05785)
- A US patent describes a latent-diffusion loop that generates plates the recognizer currently misreads and adds them back into training. **[Patent, Snippet-only]** — [USPTO 11915499](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11915499)
- Laroca 2019: character permutation balances character classes, negative images double the recognition training samples, and Darknet's built-in augmentations (crop/resize, hue/saturation/exposure) were used. Flips were applied only for vehicle detection. — [arXiv:1909.01754 HTML](https://arxiv.org/html/1909.01754)

### Inferences
- **Detector (YOLO):** Ultralytics' default mosaic plus copy-paste of plate crops onto varied vehicle and background scenes is consistent with Ghiasi et al. Pasting gpiosenka plates onto car images could also create detector training data with state labels, giving end-to-end state supervision.
- **Classifier:** the cheapest high-value step is a "camera-realism" augmentation pipeline: perspective warp, motion and Gaussian blur, JPEG artefacts, low resolution, partial occlusion of the top and bottom strips (simulating frames that hide the state name), and random erasing. Avoid flips and strong hue shifts.
- Template-rendered or GAN/diffusion plates per state are possible extensions but out of scope for a course project unless templates are available. Plate-character GANs target OCR, not state design.

### Gaps
- I found no published work that generates synthetic plates specifically to train a US *state* classifier.
- Exact per-method gains in Laroca 2025/2026 were not extracted, because only the abstract was read.
