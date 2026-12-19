# Public Bin Fill Estimates — Report Draft

**Course:** DSC293 / Pakistan Field Capstone · **Project 25/35**  
**Group:** ____________________ · **Reg # / Members:** ____________________  
**Submission date:** ____________________

> Draft for the PDF report and PPT. Insert figures from `reports/figures/` and add your group details. All numbers come from the current run (synthetic placeholder dataset, seed 42); re-run the notebook after replacing the data with approved real logs to refresh them.

---

## Abstract

Public waste bins are often observed only when they overflow. This project asks a simple question from the capstone brief: **can we predict whether a public bin is in the high-fill band before the next observation?** Using a 5-field field-log schema (`date`, `bin_code`, `slot`, `fill_band`, `service_seen`) over 14 days, 3 daylight slots per day and 12 bins (504 observations), we cleaned the logs, explored high-fill frequency and time-slot trends, engineered past-only history features, and trained three classifiers required by the brief: Logistic Regression, Decision Tree and Random Forest. On a chronological 3-day holdout, the Random Forest was selected by cross-validation F1 (0.553) and achieved F1 0.514, recall 0.760 and ROC-AUC 0.824. We deployed the model in a Streamlit dashboard that presents high-fill frequency, time-slot trends and next-slot service recommendations. Safety: only visible estimates from outside are used; bins are never touched and waste is never handled.

---

## 1. Introduction

- **Decision question:** Predict whether a bin is in the **high-fill band** (`High` vs `Medium`/`Low`).
- **Why it matters:** If high-fill bins can be anticipated, collection teams can prioritise bins before they overflow, improving cleanliness and reducing complaints.
- **Objectives:**
  1. Build a clean, reproducible dataset pipeline for the 5-field bin-fill schema.
  2. Explore high-fill frequency, slot patterns and service events (EDA).
  3. Engineer meaningful features from sparse manual observations.
  4. Train and compare **Logistic Regression, Decision Tree and Random Forest**.
  5. Evaluate with cautious metrics suitable for an imbalanced target.
  6. Deliver a working dashboard with high-fill frequency, time-slot trend and service recommendation.

**Safety / fallback rule (brief):** field observers estimate the visible fill band from outside only — with approval, 3 daylight slots per day for 14 days; no touching bins or handling waste.

---

## 2. Data

| Field | Description | Values |
|---|---|---|
| `date` | observation date | 2026-12-01 … 2026-12-14 (14 days) |
| `bin_code` | public bin identifier | B-01 … B-12 (12 bins) |
| `slot` | daylight observation slot | Morning, Midday, Evening |
| `fill_band` | visible fill band estimated from outside | Low (<35%), Medium (35–<70%), High (≥70%) |
| `service_seen` | collection/emptying observed in this slot | Yes / No |

**Source note:** `data/raw/bin_fill_log.csv` is currently **synthetic placeholder data** generated with `src/generate_data.py` (seed 42) using the exact 5-field schema and realistic behaviour (bins fill through the day, busier bins fill faster, observed services reset the bin to Low). It is clearly labelled so the pipeline can be demonstrated while approved manual collection is pending; replace the CSV with real approved logs (same columns) and re-run the notebook without code changes.

**Grid:** 14 days × 3 slots × 12 bins = **504 observations**, complete, no missing values or duplicates after cleaning.

---

## 3. Exploratory Data Analysis

### 3.1 Target distribution (`reports/figures/01_target_distribution.png`)

| Fill band | Observations | Share |
|---|---|---|
| Low | 216 | 42.9% |
| Medium | 179 | 35.5% |
| High | 109 | **21.6%** |

The positive class (High) is the minority (~1 in 5), so accuracy alone would be misleading; we use balanced class weights and report precision, recall, F1, ROC-AUC and confusion matrices.

### 3.2 High-fill frequency by bin (`02_high_fill_frequency_by_bin.png`, `06_bin_slot_heatmap.png`)

| Bin | High-fill rate |
|---|---|
| B-08 | 35.7% |
| B-02 | 33.3% |
| B-03 | 31.0% |
| B-06 | 23.8% |
| B-01, B-05, B-10 | 21.4% |
| B-09 | 19.0% |
| B-07 | 16.7% |
| B-11 | 14.3% |
| B-12 | 11.9% |
| B-04 | 9.5% |

Hotspots (B-08, B-02, B-03) are about 3.8× as likely to be High as the quietest bin (B-04), making bin identity informative.

### 3.3 Time-slot and weekday pattern (`03_high_rate_by_slot_and_weekday.png`, `04_time_slot_trend.png`)

| Slot | High-fill rate |
|---|---|
| Morning | 17.3% |
| Midday | 17.9% |
| **Evening** | **29.8%** |

Waste accumulates through the day, so the Evening slot is the riskiest. The daily high-fill rate fluctuates between roughly 11% and 31% over the 14 days with no clear monotonic trend. Weekend (22.9%) is only slightly above weekday (21.1%) in this sample.

### 3.4 Service events and leakage warning (`05_service_patterns.png`)

- `service_seen = Yes` in **25.0%** of observations: Morning 31.0%, Midday 30.4%, Evening 13.7%.
- Whenever `service_seen = Yes`, the visible fill band is **Low** (126/126 rows) because the bin was just emptied.
- Consequence: current-row `service_seen` is a **leak** for the target and is excluded from the features. Only *past* service events are used through lag features.

---

## 4. Preprocessing and Feature Engineering

### 4.1 Preprocessing (`src/features.py: clean_logs`)

1. Keep the 5 required columns; strip spaces and normalise casing (`“ high ”` → `High`; `yes/1` → `Yes`).
2. Parse dates; validate `slot`, `fill_band`, `service_seen`; drop invalid rows.
3. Drop duplicates on the natural key `(date, bin_code, slot)` (keep latest).
4. Sort by bin, date and slot order; set `slot` as an ordered categorical.
5. Target: `is_high = 1` if `fill_band == "High"` else `0`.

### 4.2 Feature engineering

Features for the observation being predicted use only **calendar information** + **strictly earlier observations of the same bin**:

| Feature | Type | Description |
|---|---|---|
| `bin_code` | categorical | bin identity (one-hot) |
| `slot` | categorical | Morning / Midday / Evening (one-hot) |
| `day_of_week` | categorical | Monday … Sunday (one-hot) |
| `is_weekend` | numeric | Saturday/Sunday indicator |
| `lag1_fill_num` | numeric | previous observation’s fill band (Low=0, Medium=1, High=2) |
| `lag2_fill_num` | numeric | fill band two observations ago |
| `fill_trend` | numeric | `lag1 - lag2` (filling or recently emptied) |
| `same_slot_prev_day_fill` | numeric | fill band in the same slot yesterday |
| `roll3_mean_fill` | numeric | mean numeric fill band over previous 3 observations |
| `roll3_high_rate` | numeric | High share in previous 3 observations |
| `roll6_high_rate` | numeric | High share in previous 6 observations |
| `prev_service_seen` | numeric | service seen in the previous observation |
| `slots_since_last_service` | numeric | slots since the last observed service (capped at 12) |
| `service_slots_recent` | numeric | number of observed services in previous 3 observations |

The first 3 observations of each bin are warm-up (incomplete 3-slot lags) and are dropped → **468 modelling rows**.

### 4.3 Leakage and resampling safeguards

- Current-row `service_seen` is not a feature; a unit test verifies that flipping an observation’s own `service_seen` does not change its own features.
- Optional **training-only** random oversampling (`random_oversample`) is implemented but disabled (`USE_OVERSAMPLING = False`) because `class_weight="balanced"` already handles the ~21% positive rate. The test set is never resampled, and CV is computed on original training folds.
- Preprocessing (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) is fitted inside each pipeline on training data only.

---

## 5. Models and Experimental Setup

- **Split:** chronological — last 3 days (2026-12-12 → 2026-12-14, 108 rows) = holdout test; earlier rows (2026-12-02 → 2026-12-11, 360 rows) = training. High-fill rate: train 20.8%, test 23.1% (25 positives).
- **Cross-validation:** 5-fold stratified CV on the training period, reporting accuracy, precision, recall, F1, ROC-AUC.
- **Models:**
  - **Logistic Regression** — interpretable linear baseline, `max_iter=2000`, `class_weight="balanced"`.
  - **Decision Tree** — `max_depth=5`, `min_samples_leaf=6`, `class_weight="balanced"`.
  - **Random Forest** — 300 trees, `max_depth=8`, `min_samples_leaf=3`, `class_weight="balanced"`.
- **Selection rule:** best model = highest mean **CV F1** on the training period; the test set is used once for the final evaluation.
- Random state 42 for reproducibility.

---

## 6. Results

### 6.1 Model comparison (test = last 3 days, 108 rows; figures `08_model_comparison.png`, `09_roc_curves.png`, `10_confusion_matrices.png`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 | CV ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.657 | 0.364 | 0.640 | 0.464 | 0.764 | 0.523 | 0.814 |
| Decision Tree | **0.694** | 0.423 | **0.880** | **0.571** | **0.829** | 0.530 | 0.765 |
| **Random Forest** ✅ | 0.667 | 0.388 | 0.760 | 0.514 | 0.824 | **0.553** | **0.838** |

### 6.2 Confusion matrices (holdout test, `[[TN, FP], [FN, TP]]`)

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Logistic Regression | 55 | 28 | 9 | 16 |
| Decision Tree | 53 | 30 | 3 | 22 |
| **Random Forest** | 53 | 30 | 6 | 19 |

**Selected model: Random Forest.** It has the best training-period CV F1 (0.553) and CV ROC-AUC (0.838); on the untouched holdout it catches 19 of 25 high-fill observations (recall 0.760) with F1 0.514 and ROC-AUC 0.824. The Decision Tree has the highest holdout F1/recall but its single-tree structure generalises less stably (CV ROC-AUC 0.765). Logistic Regression is weakest but transparent.

### 6.3 What drives the predictions (`11_feature_importance.png`)

- Random Forest top features: `lag1_fill_num` (0.225), `slots_since_last_service` (0.152), `fill_trend` (0.099), `prev_service_seen` (0.068), `roll3_mean_fill` (0.061), `roll6_high_rate` (0.055), `service_slots_recent` (0.051), plus small boosts from `slot_Evening` and bin identity.
- Decision Tree places ~77% of importance on `lag1_fill_num`, then `slot_Evening` (0.071) and `slots_since_last_service` (0.042).
- Interpretation: a bin that was already high/rising, and has gone several slots without a service, is much more likely to be high again; Evening adds extra risk.

---

## 7. Dashboard (Streamlit, `app.py`)

Run: `pip install -r requirements.txt` → `streamlit run app.py` → open `http://localhost:8501`.

| Tab | Features |
|---|---|
| **Dashboard** | KPI cards; high-fill frequency by bin; 14-day time-slot trend; high-fill rate by slot and weekday; bin × slot heatmap; fill-band mix; service-seen rates; **next-slot service recommendation table** ranking bins by predicted P(high-fill) |
| **Predict High-Fill** | Select bin, date, slot → P(high-fill), predicted class (≥0.5 = High), risk label and action; recent observations of the bin; engineered feature row used by the model |
| **Model Comparison** | Test/CV metrics table; grouped bar chart; confusion matrices; ROC curves; feature importance of deployed model; dataset & training details |

**Service recommendation rule:** P(high-fill) ≥ 0.60 → 🔴 High risk — schedule collection before the next slot; 0.35–0.60 → 🟠 Monitor at next slot; < 0.35 → 🟢 Low risk — routine check. Staff confirm visibly; predictions are decision support, not orders.

Example: for **B-02 on 2026-12-15 (Tuesday) Evening**, the model estimates P(high-fill) ≈ 64% → High risk (exact value may change after retraining on real data).

---

## 8. Discussion, Limitations and Responsible Use

- **Synthetic data caveat:** all results reflect the simulated placeholder logs; real field logs will change class balance, service behaviour and metrics. Retrain after collecting approved real data.
- **Small sample:** 468 modelled rows and a 3-day holdout make test metrics noisy (25 positives). CV scores are reported alongside to reduce reliance on one split.
- **Precision vs recall trade-off:** balanced class weights favour catching high-fill bins (recall 0.76–0.88) at the cost of false alarms (precision ~0.39–0.42). For service planning, missing a full bin is usually costlier than an extra check.
- **History dependence:** predictions need a few earlier observations per bin; a newly added bin or gaps in logging weaken history features.
- **Safety/ethics:** visible estimates only; no touching bins, no handling waste, no personal data. Predictions support human decisions and must be confirmed visually.

---

## 9. Conclusion and Future Work

The project delivers the full pipeline requested by the brief: cleaned 5-field bin-fill logs, EDA, past-only feature engineering, three classifiers (Logistic Regression, Decision Tree, Random Forest), a cautious evaluation on a chronological holdout, and a working Streamlit dashboard with high-fill frequency, time-slot trend and service recommendations. Random Forest is the selected model (CV F1 0.553; holdout ROC-AUC 0.824). Future work: collect approved real logs for the full 14-day protocol, add more bins/slots or weather/holiday context, tune decision thresholds with staff, and retrain periodically as new logs arrive.

---

## 10. Reproducibility

| Artifact | Path |
|---|---|
| Raw logs | `data/raw/bin_fill_log.csv` |
| Synthetic generator | `src/generate_data.py` (`python src/generate_data.py`) |
| Cleaning & features | `src/features.py` |
| Colab notebook (executed) | `notebooks/DSC293_BinFill_Colab.ipynb` |
| Models | `models/*.joblib`, `models/best_model.joblib` |
| Comparison & metrics | `models/model_comparison.csv`, `models/metrics.json` |
| Figures | `reports/figures/01…11_*.png` |
| Dashboard | `app.py` (`streamlit run app.py`) |
| Tests | `tests/test_pipeline.py` (`python tests/test_pipeline.py`) |

**References:** Pedregosa et al. (2011) *Scikit-learn: Machine Learning in Python*, JMLR 12; Breiman (2001) *Random Forests*, Machine Learning 45; Streamlit documentation (https://docs.streamlit.io).
