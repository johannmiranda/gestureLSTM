# Recognition of Dynamic Gestures Using Recurrent Neural Networks

**Vanilla RNN vs. LSTM vs. GRU on eight dynamic signs from ASL Citizen**

Anthony Campodónico Criado · Johann Miranda Cardenas
Master's Program in Artificial Intelligence, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru

---

## Overview

Sign language recognition is a sequence classification problem: a single frame does not define a sign. The sign comes from the path of the hands, their shape, and their position relative to the body over time.

This project compares three recurrent architectures for isolated dynamic sign recognition from body landmarks:

- a **simple (vanilla) RNN** (Elman, tanh),
- an **LSTM**,
- a **GRU**.

Each video is represented by **67 MediaPipe Holistic landmarks** (25 pose points plus 21 per hand), normalized relative to the body and resampled to **32 time steps**. Every model is trained with **10 random seeds** and evaluated on **100 videos from 11 signers never seen during training**. The models are then compared with **hypothesis tests**, not only by mean accuracy.

**Main result:** mean test accuracies were **0.786 (RNN)**, **0.778 (LSTM)** and **0.815 (GRU)**, with **no statistically significant differences** (Friedman p = 0.12; Cochran's Q p = 0.61). The **vanilla RNN (22,280 parameters)** was selected as the smallest adequate model. It runs live in a **Chrome extension** and an **Android app**, fully on-device.

### Hypotheses

- **H0:** There are no significant differences in test accuracy between the three architectures.
- **H1:** The gated architectures (LSTM and GRU) outperform the simple RNN.

**Outcome: H0 is not rejected.**

---

## Dataset

[ASL Citizen](https://doi.org/10.48550/arXiv.2304.05934) (Desai et al., 2023) has 83,399 videos of 2,731 signs recorded by 52 signers in real-world settings. Eight signs were selected because they are common in daily life or have contrasting trajectories:

`BYE` · `GOOD` · `HAPPY` · `HELLO` · `HELP` · `HOMEWORK` · `MORNING` · `VANILLA`

The project keeps the **official split**, which does not repeat participants across subsets:

| Subset     | BYE | GOOD | HAPPY | HELLO | HELP | HOMEWORK | MORNING | VANILLA | Total |
|------------|----:|-----:|------:|------:|-----:|---------:|--------:|--------:|------:|
| Train      | 15  | 15   | 15    | 14    | 13   | 13       | 14      | 15      | **114** |
| Validation | 3   | 4    | 4     | 4     | 5    | 5        | 4       | 3       | **32**  |
| Test (11 unseen signers) | 12 | 12 | 12 | 14 | 13 | 11  | 14      | 12      | **100** |
| Total      | 30  | 31   | 31    | 32    | 31   | 29       | 32      | 30      | **246** |

The video list for each split is defined in `part.xlsx`.

---

## Pipeline

```
Video ──► MediaPipe Holistic ──► Dominant hand ──► Fill & trim ──► Body normalization ──► Resample ──► RNN / LSTM / GRU ──► 8 classes
13–31 fps   67 points/frame       mirror lefties     hand segment     shoulder-based          32 steps     136 features/step
```

![Prototype workflow](docs/images/pipeline.png)

### Landmark extraction and preprocessing (`01_getLandmark.ipynb`)

1. **Extraction:** MediaPipe Holistic in VIDEO mode keeps pose points 0–24 (down to the waist; legs are discarded) and the 21 joints of each hand, as (x, y). Raw results are cached in `landmarks_raw/`. Mean detection rate per frame: pose 100%, right hand 29.8%, left hand 22.7%.
2. **Aspect-ratio correction:** x is multiplied by width/height so x and y share the same scale.
3. **Dominant hand:** the hand detected in more frames, or, on a tie, the one with more vertical wrist travel. Videos of left-handed signers are **mirrored** (x → −x, left/right points swapped), so every video looks right-handed. 80 of 246 videos were mirrored.
4. **Missing hands:** gaps between detections are filled by linear interpolation. Before the first and after the last detection, the hand keeps its nearest shape, attached to the pose wrist. Two binary flags (`dom_present`, `nodom_present`) record real detections.
5. **Temporal cropping:** only the segment with hands is kept, plus a 3-frame margin. If fewer than 5 frames have hands, the full video is used. Result: 14 to 157 frames (median 37).
6. **Body normalization:** the origin is the shoulder midpoint and the unit is the shoulder width, both computed as the **median over the video**, so the real hand trajectory is preserved:

   ```
   c  = median((left_shoulder + right_shoulder) / 2)
   w  = median(‖left_shoulder − right_shoulder‖)
   p' = (p − c) / w
   ```

7. **Temporal resampling:** each sequence is interpolated to exactly **T = 32** steps, which removes differences in frame rate and duration.

Each video becomes a **32 × 136** matrix (134 coordinates + 2 presence flags). Features are standardized with the training-set mean and standard deviation, which are stored with the model for inference.

Output: `getLandmark.csv`, with one row per (video, time step) (7,872 rows × 157 columns).

After normalization, each sign shows its own path. HELLO reaches the highest position, GOOD moves down steadily in the second half, and HAPPY, HELP and VANILLA stay at a similar height, so hand shape is what tells them apart.

![Mean trajectory of the dominant wrist per class](docs/images/wrist_trajectories.png)

---

## Models

All three networks share the same structure. Only the recurrent cell changes.

```
Input 32×136 ─► Recurrent layer (64) ─► dropout 0.3 ─► Recurrent layer (64) ─► [last state ; temporal mean] (128) ─► Linear(8) + softmax
```

| Model | Cell            | Parameters | float32 memory | int8 memory | ms / video (CPU, 1 thread) |
|-------|-----------------|-----------:|---------------:|------------:|---------------------------:|
| RNN   | Elman, tanh     | **22,280** | **87.0 KB**    | **21.8 KB** | 0.369 |
| LSTM  | 3 gates + cell  | 86,024     | 336.0 KB       | 84.0 KB     | **0.262** |
| GRU   | 2 gates         | 64,776     | 253.0 KB       | 63.3 KB     | 1.019 |

Parameters per recurrent layer: `g · (h·d + h² + 2h)`, where g = 1 (RNN), 4 (LSTM) or 3 (GRU).

### Training protocol (identical in notebooks 02, 03 and 04)

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr = 1e-3, weight decay = 1e-3 |
| Batch size | 16 videos |
| Loss | Cross-entropy |
| Gradient clipping | norm ≤ 1.0 |
| Early stopping | patience 40 epochs on validation loss (max 400), best epoch restored |
| Data augmentation (train only) | Gaussian noise σ = 0.02 shoulder widths, scale ±10%, rotation ±10°, temporal shift ±3 steps |
| Seeds | 10 (0–9), paired across models |
| Seed selection | by **validation** accuracy (the test set is used only for measurement) |
| Decision threshold | τ = 0.70: below it, the video is left **unclassified** |

### Metrics

Besides accuracy and macro F1, the confidence threshold gives three extra metrics:

- **Coverage:** fraction of videos with max probability ≥ τ.
- **Accuracy on classified videos:** accuracy over the videos above the threshold.
- **Effective accuracy:** correct *and* above the threshold, divided by all videos.

---

## Results

### Test performance (mean ± SD over 10 seeds)

| Metric | RNN | LSTM | GRU |
|---|---|---|---|
| Accuracy | 0.786 ± 0.039 | 0.778 ± 0.040 | **0.815 ± 0.027** |
| Macro F1 | 0.779 ± 0.041 | 0.767 ± 0.043 | **0.807 ± 0.029** |
| Coverage (τ = 0.70) | **0.939 ± 0.032** | 0.869 ± 0.110 | 0.912 ± 0.051 |
| Accuracy on classified videos | 0.814 ± 0.037 | 0.829 ± 0.031 | **0.855 ± 0.019** |
| Effective accuracy | 0.764 ± 0.043 | 0.719 ± 0.088 | **0.780 ± 0.049** |
| Validation accuracy | **0.956 ± 0.047** | 0.912 ± 0.044 | 0.941 ± 0.031 |
| Epochs until stopping | 89–190 | 57–127 | 66–145 |

Validation accuracy is 13 to 17 points above test accuracy. This gap shows how hard it is to generalize to new signers.

![Distribution of test metrics over the 10 seeds](docs/images/seed_metrics_boxplots.png)

![Test accuracy by seed](docs/images/test_accuracy_by_seed.png)

### Training curves

All three networks overfit: training loss falls to about 0.004 while validation loss stalls, and early stopping restores the best epoch. The RNN has the noisiest curves, the LSTM stalls earliest, and the GRU has the smoothest curves.

![Loss curves of the three networks (10 seeds each, log scale)](docs/images/loss_curves_all.png)

### LSTM in detail

The LSTM is the largest model (86,024 parameters), but it did not outperform the others:

- **Lowest mean test accuracy** (0.778) and **lowest effective accuracy** (0.719 ± 0.088).
- **Least stable coverage** (0.869 ± 0.110). With seeds 0 and 5 it classified only 66% and 70% of the test videos above the 0.70 threshold.
- **Earliest stopping** (57–127 epochs): validation loss stops improving at around epoch 30.
- Its weakest classes are **VANILLA** (ensemble recall 0.42) and **MORNING**. The deployed seed confuses 5 of 14 MORNING videos with VANILLA.
- Its best class compared with the others is **BYE** (ensemble recall 0.92, against 0.67 for the RNN).

![LSTM metrics for each seed](docs/images/lstm_seed_metrics.png)

The next figure shows how coverage and effective accuracy change with the confidence threshold. The thin orange lines are the individual LSTM seeds. The LSTM gives lower confidence than the RNN and GRU, and its seeds vary much more.

![Coverage and effective accuracy vs. threshold](docs/images/lstm_threshold_curves.png)

![LSTM confusion matrices: deployed seed and 10-seed ensemble](docs/images/lstm_confusion.png)

### Statistical comparison (`05_statCompare.ipynb`, α = 0.05)

**Level A: training variability (10 seeds, paired by seed)**

- Friedman test: accuracy χ² = 4.20, p = 0.123, Kendall's W = 0.21; macro F1 p = 0.123; effective accuracy p = 0.232.
- Pairwise Wilcoxon tests with Holm correction: none significant (all Holm p ≥ 0.19). The rank-biserial correlation and 95% bootstrap CIs of the mean difference are also reported.

**Level B: per-video correctness (10-seed ensemble, 100 test videos)**

| Model | Ensemble accuracy | 95% CI (bootstrap by participant) | Coverage | Effective accuracy |
|---|---|---|---|---|
| RNN  | 0.830 | [0.743, 0.905] | 0.75 | 0.700 |
| LSTM | 0.840 | [0.772, 0.910] | 0.75 | 0.700 |
| GRU  | 0.860 | [0.796, 0.926] | 0.86 | 0.780 |

- Cochran's Q = 1.000, p = 0.607.
- Exact McNemar tests with Holm correction: RNN vs. LSTM 6/7 discordant cases, RNN vs. GRU 4/7, LSTM vs. GRU 1/3. All Holm p = 1.000.

### Model selection

**Rule (designed for IoT/edge devices):** among the models that are *not significantly worse* than the one with the highest mean accuracy at either level, choose the **smallest**.

GRU had the best mean accuracy, but RNN and LSTM were not significantly worse. The **RNN** was chosen: it has 3.9× fewer parameters than the LSTM and 2.9× fewer than the GRU. The choice is saved in `results/05_seleccion.json`.

### Per-class behavior

- **HELLO, HELP and HOMEWORK** were recognized without errors by all three ensembles.
- Errors concentrate in **HAPPY** (confused with GOOD) and **VANILLA** (recall 0.75 RNN, 0.42 LSTM, 0.50 GRU).
- With the deployed RNN seed, BYE is confused with HELLO in 4 of 12 videos (both use an open hand raised high).
- Only the GRU recognized every **MORNING** video.

| Recall (ensemble) | BYE | GOOD | HAPPY | HELLO | HELP | HOMEWORK | MORNING | VANILLA |
|---|---|---|---|---|---|---|---|---|
| RNN  | 0.67 | 0.83 | 0.58 | 1.00 | 1.00 | 1.00 | 0.79 | 0.75 |
| LSTM | 0.92 | 0.83 | 0.67 | 1.00 | 1.00 | 1.00 | 0.86 | 0.42 |
| GRU  | 0.83 | 0.83 | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |

![Per-class recall of the 10-seed ensembles](docs/images/per_class_recall.png)

Deployed seeds (chosen on validation): RNN seed 2 (test accuracy 0.81), LSTM seed 1 (0.79), GRU seed 7 (0.84).

![Confusion matrices of the deployed seeds](docs/images/confusion_matrices_all.png)

A t-SNE projection of the RNN's internal representation (128 dimensions) shows separate clusters for HELLO, HELP, MORNING, HOMEWORK and BYE. GOOD and HAPPY overlap.

<p align="center"><img src="docs/images/tsne_rnn.png" alt="t-SNE of the RNN representation on the test set" width="480"></p>

---

## Live inference

### Chrome extension (`06_inference_extension/`)

`06_inference.ipynb` builds a **Manifest V3** Chrome extension that classifies signs live from the webcam or a video file, **fully local**:

- The weights of the three models are exported to JSON (`models/rnn.json`, `lstm.json`, `gru.json`). The recurrent inference runs in **plain JavaScript, with no ML libraries** (`lib/rnn.js`).
- The Python preprocessing is rewritten in JavaScript (`lib/preprocess.js`).
- MediaPipe Tasks for Web (`@mediapipe/tasks-vision` 1.2.0) and the Holistic model are bundled inside the extension, because MV3 does not allow remote code.
- **Automatic segmentation:** a sign ends after 0.5 s of rest (maximum 6 s).
- **Parity check:** `test.html` compares the JavaScript output with probabilities computed in Python (`test/parity.json`). The largest probability difference is below 1e-6.
- Total size: 31.1 MB. The RNN weights take only 249.5 KB; the rest is MediaPipe.
- The user interface is in Spanish (*Modelo* = model, *Fuente* = source, *Umbral* = threshold, *Detecciones* = detections).

**Test screenshots of the web app**

The app draws the MediaPipe landmarks over the video, shows the probability of each class, and lists each detected sign with its confidence.

![Web app test: live signer](docs/images/webapp_test_live.jpg)

*Live test with the RNN (seed 2): HELLO, HAPPY, MORNING, VANILLA and HELP recognized with 94–100% confidence.*

![Web app test: ASL Citizen video](docs/images/webapp_test_asl_citizen.jpg)

*Test on an ASL Citizen video file: BYE, HOMEWORK, MORNING and HELP recognized with 97–100% confidence.*

**Install:**

1. Open `chrome://extensions`.
2. Turn on **Developer mode**.
3. Click **Load unpacked** and select the `06_inference_extension` folder.
4. Click the extension icon. The app opens in a new tab, which can request camera access.

### Android app (`07_android/`)

A small Android app (`com.aslcitizen.senas`) wraps the same web app in a `WebView`. The web files (MediaPipe, models and JS) are packaged as assets and served from a local HTTPS origin (`https://appassets.androidplatform.net/`), so the camera, `fetch` and WebAssembly work **offline**.

The APK is built **without Android Studio or Gradle**, using only the Android SDK build tools (aapt2, d8, zipalign, apksigner) and a JDK:

```powershell
.\07_android\build_apk.ps1
```

Output: `07_android/SenasASL.apk`. The web app is always taken from `06_inference_extension/`, so the extension and the Android app stay in sync.

### Demo

[Demo video (Google Drive)](https://drive.google.com/file/d/18ZBDx94rOVqq86LCrneCQgw-2TzUvgQf/view?usp=sharing)

---

## Repository structure

```
ASL_Citizen/
├── 01_kagglehub.py            # Downloads the selected ASL Citizen videos from Kaggle (list in part.xlsx)
├── 01_getLandmark.ipynb       # MediaPipe Holistic extraction + preprocessing → getLandmark.csv
├── 02_train_RNN.ipynb         # Vanilla RNN, 10 seeds
├── 03_train_LSTM.ipynb        # LSTM, 10 seeds
├── 04_train_GRU.ipynb         # GRU, 10 seeds
├── 05_statCompare.ipynb       # Friedman, Wilcoxon-Holm, Cochran's Q, McNemar, cost, model selection
├── 06_inference.ipynb         # Exports weights to JSON and builds the Chrome extension
├── 06_inference_extension/    # Chrome extension (MV3): app, JS preprocessing, JS RNN/LSTM/GRU, MediaPipe, parity test
├── 07_android/                # Android WebView app + PowerShell build script
├── docs/                      # README figures (images/) and make_charts.py, which builds the charts from results/
├── part.xlsx                  # Video list per split (train / val / test)
├── getLandmark.csv            # Temporal dataset: 246 videos × 32 steps × 136 features (+ metadata and one-hot labels)
├── landmarks_raw/             # Cached raw MediaPipe landmarks per video (.npz)
├── models/                    # 02_RNN.pt, 03_LSTM.pt, 04_GRU.pt, holistic_landmarker.task
├── results/                   # Per-seed metrics (CSV), test probabilities (NPZ), 05_seleccion.json
├── train/ val/ test/          # Downloaded videos (.mp4)
└── v1_old/                    # First version (per-frame min-max normalization, no dominant-hand correction)
```

Each `.pt` checkpoint holds the weights plus everything needed for inference: classes, feature columns, T, normalization mean/std, threshold, and hyperparameters.

---

## How to reproduce

### Requirements

Python 3.10+ with:

```powershell
pip install numpy pandas openpyxl opencv-python mediapipe torch scikit-learn scipy matplotlib tqdm pillow
```

The MediaPipe Holistic model (`holistic_landmarker.task`) must be in `models/`.

### Steps

1. **Download the videos** listed in `part.xlsx` into `train/`, `val/` and `test/`:

   ```powershell
   python 01_kagglehub.py .
   ```

2. Run the notebooks in order from the project root:
   1. `01_getLandmark.ipynb` creates `getLandmark.csv`.
   2. `02_train_RNN.ipynb`, `03_train_LSTM.ipynb` and `04_train_GRU.ipynb` train the models and write `models/*.pt` and `results/*`.
   3. `05_statCompare.ipynb` runs the statistical comparison and writes `results/05_seleccion.json`.
   4. `06_inference.ipynb` builds `06_inference_extension/`.

3. (Optional) Build the Android APK with `07_android/build_apk.ps1`.

---

## Limitations and future work

**Limitations**

- Eight signs from **ASL**, not Peruvian Sign Language (LSP).
- Small training set (114 videos) and isolated signs only.
- MediaPipe detects hands in few frames (22.7% and 29.8%), and the features are 2D coordinates. Hand shape is not fully captured, which explains the HAPPY/GOOD and VANILLA errors.
- Finding no significant difference does not prove equivalence.

**Future work**

- Extend the vocabulary to the twelve LSP signs of interest.
- Add more participants and a rejection class for out-of-vocabulary gestures.
- Evaluate fixed 1.5 s windows on continuous video.
- Compare with temporal convolutional networks.

---

## Conclusions

- Body-based normalization (shoulder origin and scale, dominant-hand mirroring) makes different people, distances and framings comparable.
- With evaluation on unseen signers and two levels of statistical testing, the vanilla RNN, LSTM and GRU show **no significant differences**. The extra complexity of gates is not justified for short sequences (T = 32) with temporal mean pooling.
- The **vanilla RNN (22,280 parameters)** is enough for a lightweight classifier that runs in the browser and on a phone.
- Sign recognition studies should report seed variability, evaluate on new signers, and apply hypothesis tests before claiming that one architecture is better.

---

## Citation

```bibtex
@misc{campodonico_miranda_2026_rnn_asl,
  title  = {Recognition of Dynamic Gestures Using Recurrent Neural Networks},
  author = {Campod{\'o}nico Criado, Anthony and Miranda Cardenas, Johann},
  year   = {2026},
  institution = {Universidad Nacional Mayor de San Marcos},
  note   = {Vanilla RNN, LSTM and GRU on eight dynamic signs from ASL Citizen}
}
```

### Key references

- Desai, A., et al. (2023). *ASL Citizen: A community-sourced dataset for advancing isolated sign language recognition.* NeurIPS 2023 Datasets and Benchmarks. https://doi.org/10.48550/arXiv.2304.05934
- Lugaresi, C., et al. (2019). *MediaPipe: A framework for building perception pipelines.* https://doi.org/10.48550/arXiv.1906.08172
- Elman, J. L. (1990). Finding structure in time. *Cognitive Science, 14*(2), 179–211.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP 2014.*
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR, 7*, 1–30.

---

## Acknowledgments

We thank the creators of **ASL Citizen** for releasing the dataset with the consent of its participants. We also thank the *Deep Learning and Neural Networks* course of the Master's program in Artificial Intelligence at UNMSM, taught by Dr. Shachi Mall (2026).

> **Note on data:** the ASL Citizen videos belong to their authors and are distributed under the dataset's own terms of use. Check those terms before redistributing videos or derived landmarks.
