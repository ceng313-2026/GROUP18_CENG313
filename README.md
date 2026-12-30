# GROUP18_CENG313: CMI – Detect Behavior with Sensor Data

Course project for CENG313 Introduction to Data Science, based on the Kaggle competition
[CMI – Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data).

**Group ID:** 18

## Team Members

| Name Surname | Student ID | GitHub Username |
|--------------|------------|-----------------|
| Ezgi Nur Temür | 23118080047 | [@ezgitemur](https://github.com/ezgitemur) |
| İrem Su Tepedelen | 23118080088 | [@1rems](https://github.com/1rems) |

## Competition Overview

The goal is to detect body-focused repetitive behaviors (BFRBs), such as hair pulling and skin picking,
using data from a wrist-worn device (Helios). Each recording (sequence) must be classified into one of
18 gestures: 8 BFRB gestures and 10 non-BFRB gestures.

**Evaluation metric:** the average of
- binary F1 (BFRB vs. non-BFRB), and
- macro F1 over the 8 BFRB gestures plus a single merged non-BFRB class.

About half of the hidden test set contains only IMU data, so models must also work without the
thermopile and ToF sensors. We therefore always train two models: one on IMU features only and one on
all sensors. At test time, the all-sensor model is used when thermopile or ToF data is present, and the
IMU-only model otherwise.

## Dataset

| File | Description |
|------|-------------|
| `train.csv` | Sensor readings, one row per time step (574,945 rows, 341 columns) |
| `train_demographics.csv` | Participant information (81 participants) |
| `test.csv`, `test_demographics.csv` | Small sample files showing the test format |

Sensor columns:
- **IMU (7):** acceleration (`acc_x/y/z`) and orientation quaternion (`rot_w/x/y/z`)
- **Thermopile (5):** temperature sensors (`thm_1`–`thm_5`)
- **ToF (320):** 5 time-of-flight sensors with 8×8 pixels each (`tof_1_v0`–`tof_5_v63`)

The data is not included in this repository (Kaggle rules and file size). It is downloaded into
`data/` via the Kaggle API inside the notebooks.

## Approach

### Assignment 1: EDA and Baselines

**Exploratory data analysis** covers dataset structure, data types, missing values, ToF "no detection" (-1)
values, duplicates, gesture distribution, sequence lengths, example sensor signals, and participant demographics.

Key findings:
- 8,151 sequences from 81 subjects; BFRB gestures are balanced, non-BFRB gestures are imbalanced.
- Sequence lengths are right-skewed (median 59, max 700 time steps).
- 57.5% of ToF pixel values are -1 (no detection), less often in BFRB sequences (50.7%)
  than in non-BFRB sequences (67.6%), so -1 values carry information.

**Preprocessing:** each sequence is summarized by the mean, std, min, and max of each sensor channel.
ToF pixels are first summarized per time step as the mean distance of detected pixels and the fraction
of pixels with no detection. Remaining missing values are filled with the column median inside the
model pipeline, fitted on the training folds only, so no information from held-out participants leaks
into training.

**Validation:** 5-fold `GroupKFold` by subject, so that each validation fold contains only unseen participants.

### Assignment 2: Proposed Solution

1. **Model:** LightGBM (gradient boosting) replaces the random forest. It handles missing values natively,
   so no imputation is needed.
2. **New features**, each motivated by the EDA or by a limitation of the baseline:
   - **Tail features:** statistics of the last 40% of each sequence. The `phase` annotation (not available
     at test time) shows that the gesture always comes at the end of a sequence.
   - **Motion features:** acceleration magnitude, linear acceleration (gravity removed with the
     orientation quaternion), and jerk.
   - **Rhythm features:** dominant frequency, its share of the spectral power, and the zero-crossing
     rate of the tail, which describe how fast and how regularly a movement repeats.
3. **Ablation study:** each feature group is evaluated separately with the same folds, and changes are
   compared fold by fold.
4. **Error analysis:** confusion matrix, per-class F1, and the most frequent confusions.

Key findings:
- Features matter more than the model: LightGBM alone gives +0.011 / +0.026 (IMU only / all sensors),
  the new features about +0.06 / +0.05 on top of that.
- Tail features are the most useful single group (+0.04 for both models).
- Detecting a BFRB is easy (binary F1 > 0.95), identifying which BFRB is hard (macro F1 0.48 / 0.62).
  The most frequent errors are different motions at the same location (neck pinch vs. neck scratch)
  and neighboring locations (eyebrow vs. eyelash).

## Results

5-fold `GroupKFold` CV scores by subject (mean ± std over folds):

| Model | Features (IMU / all) | IMU only | All sensors |
|-------|----------------------|----------|-------------|
| Majority class | 0 | – | 0.3936 |
| Random Forest, baseline features (Assignment 1) | 28 / 88 | 0.6516 ± 0.0285 | 0.7200 ± 0.0198 |
| LightGBM, baseline features | 28 / 88 | 0.6627 ± 0.0202 | 0.7457 ± 0.0150 |
| LightGBM + tail | 56 / 176 | 0.7042 ± 0.0144 | 0.7865 ± 0.0105 |
| LightGBM + tail + motion | 104 / 224 | 0.7134 ± 0.0121 | 0.7903 ± 0.0109 |
| LightGBM + tail + rhythm | 68 / 188 | 0.7130 ± 0.0121 | 0.7892 ± 0.0107 |
| **LightGBM + tail + motion + rhythm (final)** | **116 / 236** | **0.7197 ± 0.0116** | **0.7952 ± 0.0076** |

## Kaggle Score

The competition is closed, so both submissions are late submissions (scored, but not placed on the leaderboard).

| Date | Submitted by | Model | Private Score | Public Score |
|------|--------------|-------|---------------|--------------|
| 2026-11-13 | İrem Su Tepedelen | Random Forest, baseline features (Assignment 1) | 0.6931 | 0.6987 |
| 2026-12-29 | Ezgi Nur Temür | **LightGBM, final features (Assignment 2)** | **0.7567** | **0.7559** |

**Current score: 0.7567 (private), 0.7559 (public).** Screenshots are in `submissions/`.

In both submissions the private score is close to the average of the IMU-only and all-sensor CV scores
(about 0.686 and 0.7575), which shows that the subject-based cross-validation is a reliable estimate of
the test performance.

## How to Run

1. Create a Kaggle account, open the competition page, and accept the rules
   (via **Late Submission**).
2. In Kaggle, go to **Settings → API → Create Legacy API Key** to download `kaggle.json`.
3. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Google Colab
   (**File → Open notebook → GitHub**, then select this repository).
4. In Colab, open the **Secrets** panel (key icon), add the following secrets, and enable
   **Notebook access** for both:
   - `KAGGLE_USERNAME`: the `username` value from `kaggle.json`
   - `KAGGLE_KEY`: the `key` value from `kaggle.json`
5. Run all cells (**Runtime → Run all**). The first cells download the data into `data/` and clone
   this repository to import the code in `src/`. The Assignment 2 notebook takes about 2 hours,
   mostly for the ablation study.

The required packages are listed in `requirements.txt`. They are preinstalled in Colab; to run
locally, use `pip install -r requirements.txt`.

**Kaggle submission:** this is a code competition, so predictions are produced by a Kaggle notebook
through the competition's inference server. Internet access is disabled in submissions, so the
submission notebook contains a copy of `src/data.py` and the model settings of `src/models.py`,
trains the final models on all training data, and serves one prediction per test sequence.

## Repository Structure

```
GROUP18_CENG313/
├── README.md
├── requirements.txt                 # Python packages used
├── .gitignore                       # excludes data/, credentials and saved models
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA and baseline models
├── assignment2_solution.ipynb       # Assignment 2: features, ablation, error analysis, final models
├── src/
│   ├── __init__.py
│   ├── data.py                      # Data loading, sensor grouping, feature extraction
│   │                                # (whole-sequence, tail, ToF summary, motion, rhythm)
│   ├── models.py                    # Random forest, LightGBM, GroupKFold cross-validation
│   └── utils.py                     # Competition metric
├── data/                            # Not committed; downloaded via the Kaggle API
└── submissions/                     # Kaggle score screenshots (Assignment 1 and 2)
```

## Progress Log

| Date | Member | Progress |
|------|--------|----------|
| 2026-11-03 | Ezgi Nur Temür | Repository setup, `.gitignore` for data, Kaggle credentials and model files |
| 2026-11-08 | Ezgi Nur Temür | Initial EDA: data loading, class distribution, sequence lengths |
| 2026-11-09 | Ezgi Nur Temür | EDA plots, missing values, ToF analysis, example sensor signals, demographics |
| 2026-11-09 | İrem Su Tepedelen | Data loading and preprocessing utilities in `src/data.py` |
| 2026-11-10 | Ezgi Nur Temür | Sequence labels and feature extraction, competition metric (`src/utils.py`), GroupKFold cross-validation and random forest (`src/models.py`), ToF summarization, baseline models and comparison table |
| 2026-11-11 | Ezgi Nur Temür | README with project details and instructions |
| 2026-11-13 | İrem Su Tepedelen | `src/__init__.py`, `requirements.txt`, `submissions/` folder; rewritten introduction, data types, basic statistics and duplicate checks, preprocessing details, conclusion and next steps; notebook run with final outputs |
| 2026-11-13 | Ezgi Nur Temür | Notebook fixes (data download, conclusion), Kaggle submission section, README update |
| 2026-11-13 | İrem Su Tepedelen | Kaggle late submission of the baseline (private score 0.6931, public score 0.6987) |
| 2026-12-23 | Ezgi Nur Temür | Assignment 2 notebook setup, LightGBM model (`src/models.py`), comparison with the random forest on baseline features, `requirements.txt` fix |
| 2026-12-24 | Ezgi Nur Temür | IMU-only LightGBM, test column check, gesture phase analysis, tail features (`src/data.py`) |
| 2026-12-24 | İrem Su Tepedelen | Motion and rhythm features (`src/data.py`), ablation study, error analysis, final models |
| 2026-12-29 | Ezgi Nur Temür | Kaggle late submission of the final models (private score 0.7567, public score 0.7559), introduction, Kaggle submission and conclusion sections, README update for Assignment 2 |
| 2026-12-30 | İrem Su Tepedelen | Assignment 1 public score and submission screenshot, notebook runtime correction in README |
