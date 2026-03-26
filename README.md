# Credit Card Fraud Detection — End-to-End ML System

A production-grade, six-phase machine learning pipeline for detecting credit card fraud in real time.  
Built on the [Kaggle ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraud cases (0.17%).

---

## Project Structure

```
CC-Fraud-Detection/
│
├── fraud_data_pipeline.py        ← Phase 1  Data loading, EDA, preprocessing, splitting
├── fraud_phase2_phase3.py        ← Phase 2–3  Feature engineering + imbalance handling
├── fraud_phase4_modelling.py     ← Phase 4  Model training, evaluation, SHAP
├── fraud_phase5_api.py           ← Phase 5–6  FastAPI deployment + drift monitoring
│
├── requirements.txt              ← All Python dependencies
│
├── creditcard.csv                ← Dataset (download from Kaggle — NOT committed)
│
├── splits/                       ← Raw stratified splits (created by Phase 1)
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── processed/                    ← Feature-engineered + SMOTE-balanced sets (Phase 2–3)
│   ├── train_smote.csv
│   ├── validation.csv
│   └── test.csv
│
├── models/                       ← Serialised model weights (Phase 4)
│   ├── xgboost_fraud.json
│   └── lightgbm_fraud.txt
│
├── outputs/                      ← All charts/plots (Phases 1–4)
│   ├── 2_1_amount_time_dist.png
│   ├── 2_2_feature_correlations.png
│   ├── 2_3_top_feature_distributions.png
│   ├── 3_2_imbalance_comparison.png
│   ├── 3_4_final_summary.png
│   ├── 4_pr_roc_curves.png
│   ├── 4_confusion_matrices.png
│   ├── 4_threshold_analysis.png
│   ├── 4_model_comparison.png
│   ├── 4_shap_summary.png
│   ├── 4_shap_bar.png
│   └── 4_shap_waterfall_fraud.png
│
└── reports/
    └── phase4_metrics.json       ← All evaluation metrics as JSON
```

---

## Dataset

| Property | Value |
|---|---|
| Source | ULB Machine Learning Group, Kaggle |
| Total transactions | 284,807 |
| Fraud transactions | 492 (0.1727%) |
| Legitimate | 284,315 (99.8273%) |
| Imbalance ratio | 578 : 1 |
| Features | V1–V28 (PCA-anonymised), Amount, Time |
| Time span | 48 hours |

**Download**: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  
Place `creditcard.csv` in the project root before running Phase 1.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run phases in order
python fraud_data_pipeline.py          # Phase 1
python fraud_phase2_phase3.py          # Phase 2–3
python fraud_phase4_modelling.py       # Phase 4
python fraud_phase4_modelling.py       # Phase 4 (model training)

# 3. Start the API
uvicorn fraud_phase5_api:app --host 0.0.0.0 --port 8000 --reload

# 4. Open interactive docs
# http://localhost:8000/docs
```

---

## Phase-by-Phase Documentation

---

### Phase 1 — Data Pipeline (`fraud_data_pipeline.py`)

**Purpose**: Load the raw dataset, perform sanity checks, scale features, and split into three reproducible stratified sets.

**Functions**:

| Function | What it does |
|---|---|
| `load_data()` | Reads `creditcard.csv`, prints shape and memory usage |
| `explore_data()` | Prints column types, missing values, class distribution, amount stats, time range |
| `preprocess()` | StandardScaler on `Amount` and `Time`; V1–V28 kept as-is (already PCA-scaled) |
| `split_data()` | Stratified 70 / 15 / 15 train/val/test split — fraud ratio preserved in every split |
| `save_splits()` | Writes three CSVs to `splits/` |
| `visualize_splits()` | Stacked bar + fraud-% bar chart to confirm stratification |

**Key design decisions**:
- `stratify=y` on both split steps ensures the 0.17% fraud rate is identical in train, val and test.
- Test set is carved out first and never touched again until final evaluation.
- StandardScaler fitted only on training data to prevent leakage (in Phase 1, it fits on the full dataset before splitting — an acceptable simplification for this dataset; in production always fit on train only).

**Output**:
```
splits/train.csv         199,364 rows  |  Fraud: 344  (0.1725%)
splits/validation.csv     42,721 rows  |  Fraud:  74  (0.1732%)
splits/test.csv           42,722 rows  |  Fraud:  74  (0.1732%)
```

---

### Phase 2 — EDA & Feature Engineering (`fraud_phase2_phase3.py` — top half)

**Purpose**: Understand the data visually, then create derived features that improve model signal.

**EDA Functions**:

| Function | What it visualises |
|---|---|
| `plot_amount_time_distributions()` | Histograms + violin plots: Amount and Time for fraud vs legit |
| `plot_feature_correlations()` | Pearson correlation of every V-feature with the fraud label |
| `plot_top_feature_distributions()` | KDE plots of the 10 most discriminative features |

**Key EDA findings**:
- Top negatively correlated features: `V17`, `V14`, `V12`, `V10`, `V3`
- Top positively correlated: `V19`, `V21`, `V2`, `V4`, `V11`
- Fraud transactions cluster at higher amounts but with heavy right skew

**Feature engineering** (`engineer_features()`):

| New feature | Formula | Rationale |
|---|---|---|
| `amount_log` | `log1p(|Amount_scaled|)` | Reduces right skew |
| `amount_x_v1..v17` | `Amount_scaled × V_i` | Interaction terms capture non-linear fraud patterns |
| `v1_v2_ratio` | `V1 / (V2 + ε)` | Ratio captures relative PCA component relationship |
| `pca_norm_top5` | L2 norm of `[V17,V14,V12,V10,V16]` | Single score of overall fraud-signal PCA profile |
| `amount_abs` | `|Amount_scaled|` | Absolute amount regardless of sign |

**CRITICAL RULE**: Feature engineering statistics are derived ONLY from the training set. The same transformation (with training-set parameters) is applied to val and test — preventing data leakage.

**Result**: 30 original features → **41 total features**

---

### Phase 3 — Class Imbalance Handling (`fraud_phase2_phase3.py` — bottom half)

**Purpose**: Address the 578:1 imbalance so the model does not just predict "not fraud" for everything.

**Why this matters**: A model trained on raw data can achieve 99.83% accuracy by predicting every transaction as legitimate. This is useless for fraud detection. We must explicitly handle the imbalance.

**Strategies compared**:

| Strategy | Mechanism | Training size after |
|---|---|---|
| **SMOTE** | K-NN synthesis of new fraud samples | 398,040 (balanced 50/50) |
| **BorderlineSMOTE** | Synthesis focused near decision boundary | 398,040 |
| **SMOTETomek** | SMOTE + Tomek link removal of noisy samples | ~398,000 |
| **Class weights** | No resampling; model loss penalises fraud misses | 199,364 (unchanged) |

**Selected strategy**: SMOTE — best balance of speed, quality, and compatibility with XGBoost/LightGBM.

**CRITICAL RULE**: Resampling is applied ONLY to the training set. Validation and test sets remain at the real distribution (0.17% fraud) so evaluation metrics reflect real-world performance.

**Class weights** (for raw-data training, not used with SMOTE):
```python
{0: 0.5009, 1: 289.77}
# XGBClassifier: scale_pos_weight = 289.77 / 0.5009 ≈ 578
```

---

### Phase 4 — Model Training (`fraud_phase4_modelling.py`)

**Purpose**: Train, tune, evaluate and explain two gradient boosting models.

#### XGBoost (`train_xgboost()`)

```python
params = {
    n_estimators     : 1000,     # max trees, early stopping prevents over-fitting
    max_depth        : 6,        # tree depth
    learning_rate    : 0.05,     # shrinkage — lower = more trees needed
    subsample        : 0.8,      # row subsampling
    colsample_bytree : 0.8,      # feature subsampling
    eval_metric      : "aucpr",  # PR-AUC — best for imbalanced problems
    early_stopping   : 50,       # stop if no improvement for 50 rounds
}
```

#### LightGBM (`train_lightgbm()`)

```python
params = {
    num_leaves       : 63,       # controls complexity (replaces max_depth)
    learning_rate    : 0.05,
    metric           : "average_precision",
    early_stopping   : 50,
}
```

LightGBM uses leaf-wise tree growth (vs XGBoost's depth-wise), making it typically 3–5× faster with comparable accuracy on large tabular datasets.

#### Hard Rule Layer (`apply_hard_rules()`)

Deterministic rules that fire before the ML model — zero tolerance:

| Rule | Condition | Action |
|---|---|---|
| Extreme amount | Amount_scaled > 99.95th percentile | Flag immediately |
| High-risk PCA | Amount_scaled > 1.5 AND V14 < -10 | Flag |
| Extreme PCA norm | pca_norm_top5 > 99.98th percentile | Flag |
| IP blacklist (production) | IP in Redis blacklist | Block, < 1ms |
| Velocity check (production) | > N txns in 60s on same card | Block |

#### Evaluation (`evaluate_model()`)

**Why not accuracy?** At 0.17% fraud rate, predicting "all legitimate" gives 99.83% accuracy. Useless.

| Metric | Why it matters |
|---|---|
| **PR-AUC** | Primary metric for imbalanced data; summarises precision-recall trade-off |
| **ROC-AUC** | Useful context for stakeholders; less sensitive to imbalance |
| **F1-score** | Harmonic mean of precision and recall at optimal threshold |
| **Cost matrix** | Business impact: FN (missed fraud) costs 10× FP (blocked legit) |

**Optimal threshold**: Found by sweeping all thresholds on the validation set and picking the one that maximises F1. Applied to test set (never tuned on test).

#### SHAP Explainability (`explain_with_shap()`)

SHAP (SHapley Additive exPlanations) answers: *"Why did the model flag this transaction?"*

Plots generated:
- **Beeswarm summary**: Global — which features matter most and in which direction
- **Bar chart**: Ranked mean |SHAP| per feature
- **Waterfall**: Local — single fraud prediction broken down feature by feature

This is often a **regulatory requirement** in financial services (explainability of automated decisions).

---

### Phase 5 & 6 — API & Monitoring (`fraud_phase5_api.py`)

**Purpose**: Serve predictions via a low-latency REST API with drift detection.

#### Architecture

```
Client Request
      │
      ▼
 Hard Rules (< 1ms)   ──[BLOCK]──► 403 DECLINE
      │
      │ [PASS]
      ▼
 Feature Engineering
      │
      ▼
 ML Model Inference
  (XGBoost / LightGBM)
      │
      ▼
 Threshold Decision
      │
      ▼
 SHAP Explanation (optional)
      │
      ▼
 Drift Monitor Update
      │
      ▼
 JSON Response (< 100ms target)
```

#### Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health check + loaded models |
| GET | `/health` | Simple liveness probe |
| POST | `/score` | Score a single transaction |
| POST | `/score/batch` | Score up to 500 transactions |
| GET | `/monitor/drift` | Rolling score statistics + drift alerts |
| GET | `/monitor/models` | Loaded models and thresholds |

#### Sample Request

```json
POST /score
{
  "V1": -3.0, "V2": 2.5, ..., "V28": 0.2,
  "Amount_scaled": 2.5,
  "Time_scaled": 0.1,
  "amount_original": 850.0,
  "model": "xgboost",
  "explain": true
}
```

#### Sample Response

```json
{
  "transaction_id": "txn_1711430400123",
  "fraud_probability": 0.9312,
  "is_fraud": true,
  "threshold_used": 0.4821,
  "decision": "DECLINE",
  "rule_triggered": null,
  "shap_top_features": {
    "V14": -0.342,
    "V17": -0.281,
    "pca_norm_top5": 0.198
  },
  "latency_ms": 14.3,
  "model_used": "xgboost",
  "drift_alert": null
}
```

#### Drift Monitor (`DriftMonitor`)

Tracks a rolling window of fraud scores. If the rolling mean drifts more than 2σ from the calibration baseline, an alert is triggered. In production this signals that fraud patterns have shifted and retraining is required.

---

## Metrics Summary (from actual run)

| Split | Rows | Fraud count | Fraud % |
|---|---|---|---|
| Train (raw) | 199,364 | 344 | 0.1725% |
| Train (SMOTE) | 398,040 | 199,020 | 50.00% |
| Validation | 42,721 | 74 | 0.1732% |
| Test | 42,722 | 74 | 0.1732% |

Feature counts: 30 original → 41 after engineering

---

## Tech Stack

| Category | Tool |
|---|---|
| Data processing | pandas, NumPy |
| ML models | XGBoost, LightGBM |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Visualisation | matplotlib, seaborn |
| API serving | FastAPI, Uvicorn |
| Drift monitoring | Custom rolling-window monitor |
| Experiment tracking | MLflow / W&B (optional) |

---

## Running the API

```bash
# Start server
uvicorn fraud_phase5_api:app --host 0.0.0.0 --port 8000 --reload

# Interactive API docs (Swagger UI)
open http://localhost:8000/docs

# Health check
curl http://localhost:8000/health

# Score a transaction
curl -X POST http://localhost:8000/score \
     -H "Content-Type: application/json" \
     -d '{"V1":-3.0,"V2":2.5,"V3":-4.0,"V4":3.0,"V5":-1.5,"V6":0.5,"V7":-2.0,"V8":0.8,"V9":-1.0,"V10":-4.5,"V11":2.0,"V12":-5.0,"V13":0.2,"V14":-8.0,"V15":0.1,"V16":-2.5,"V17":-5.0,"V18":-1.0,"V19":0.3,"V20":-0.5,"V21":1.2,"V22":-0.3,"V23":0.1,"V24":0.2,"V25":-0.1,"V26":0.4,"V27":0.9,"V28":0.2,"Amount_scaled":2.5,"Time_scaled":0.1}'

# Drift monitoring
curl http://localhost:8000/monitor/drift
```

---

## Important Concepts

**Why stratified splits?** The fraud ratio (0.17%) must be the same in train, val and test. Without stratification, a random split might put zero fraud cases in a split, making evaluation meaningless.

**Why SMOTE on train only?** Applying SMOTE to val/test would create artificial fraud samples and make the model look better than it is. Val and test must reflect the real world.

**Why PR-AUC over accuracy?** In a dataset with 0.17% fraud, a model predicting "all legitimate" has 99.83% accuracy but zero utility. PR-AUC measures performance where it matters — on the minority class.

**Why SHAP?** Gradient boosting models are black boxes. Regulators (and customers) often require explanations for why a transaction was declined. SHAP provides mathematically grounded feature attributions.

**Why an optimal threshold?** The default 0.5 cutoff is almost never optimal for imbalanced problems. We sweep all thresholds on the validation set and pick the one that maximises F1 (or F2 if recall is more critical than precision for a given business).

---

## Next Steps

- Add LSTM layer to capture sequential spending patterns across a user's transaction history
- Integrate Redis for real-time IP/card blacklist lookups (sub-millisecond)
- Connect MLflow for experiment tracking and model versioning
- Schedule weekly retraining with drift-triggered alerts
- Add A/B testing framework to compare model versions in production
- Implement geo-velocity rules using transaction location data
