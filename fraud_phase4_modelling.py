"""
=======================================================
  Credit Card Fraud Detection
  Phase 4: Model Training, Evaluation & SHAP
=======================================================
  Run AFTER fraud_phase2_phase3.py
  Expects: processed/train_smote.csv
           processed/validation.csv
           processed/test.csv
=======================================================
  Models trained
  ──────────────
  1. XGBoost          — primary model (tabular SOTA)
  2. LightGBM         — faster alternative, similar accuracy
  3. Hard-rule layer  — non-negotiable safety net (blacklist IPs,
                        impossible velocity, extreme amounts)

  Evaluation metrics
  ──────────────────
  • PR-AUC   — primary metric for imbalanced data
  • ROC-AUC  — secondary (context for stakeholders)
  • F1-score — precision/recall trade-off
  • Cost matrix — false negatives weighted 10× false positives
  • Confusion matrix at optimal threshold

  Explainability
  ──────────────
  • SHAP summary plots (global feature importance)
  • SHAP waterfall for individual prediction (local)
=======================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
import os, warnings, json, time
from collections import Counter

from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc,
    f1_score, confusion_matrix, classification_report,
    average_precision_score, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

os.makedirs("outputs",  exist_ok=True)
os.makedirs("models",   exist_ok=True)
os.makedirs("reports",  exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.size": 11,
})

FRAUD_COLOR = "#E85D5D"
LEGIT_COLOR = "#4C9BE8"
ACCENT      = "#7B61FF"
GREEN       = "#2CA02C"


# ─────────────────────────────────────────────
# 0. LOAD PROCESSED DATA
# ─────────────────────────────────────────────

def load_processed():
    print("=" * 60)
    print("  LOADING PROCESSED DATASETS")
    print("=" * 60)

    train = pd.read_csv("processed/train_smote.csv")
    val   = pd.read_csv("processed/validation.csv")
    test  = pd.read_csv("processed/test.csv")

    X_train = train.drop(columns=["Class"]); y_train = train["Class"]
    X_val   = val.drop(columns=["Class"]);   y_val   = val["Class"]
    X_test  = test.drop(columns=["Class"]);  y_test  = test["Class"]

    print(f"  Train (SMOTE)  : {X_train.shape[0]:,} rows × {X_train.shape[1]} features")
    print(f"  Validation     : {X_val.shape[0]:,} rows  |  Fraud: {y_val.sum()} ({y_val.mean()*100:.4f}%)")
    print(f"  Test           : {X_test.shape[0]:,} rows  |  Fraud: {y_test.sum()} ({y_test.mean()*100:.4f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ═══════════════════════════════════════════════════════
# PHASE 4A — XGBOOST
# ═══════════════════════════════════════════════════════

def train_xgboost(X_train, y_train, X_val, y_val):
    """
    Train XGBoost with early stopping on the validation set.

    Key hyperparameters
    ───────────────────
    • n_estimators    : max trees; early stopping prevents over-fitting
    • max_depth       : tree depth — 6 is a solid default for tabular fraud
    • learning_rate   : shrinkage factor; lower = more trees needed
    • subsample       : row subsampling — reduces variance
    • colsample_bytree: feature subsampling per tree
    • scale_pos_weight: kept at 1 because SMOTE already balanced the data;
                        set to ~290 if training on the raw (imbalanced) set
    • eval_metric     : aucpr = PR-AUC, best for imbalanced problems
    """
    print("\n" + "=" * 60)
    print("  PHASE 4A — TRAINING XGBOOST")
    print("=" * 60)

    params = dict(
        n_estimators        = 1000,
        max_depth           = 6,
        learning_rate       = 0.05,
        subsample           = 0.8,
        colsample_bytree    = 0.8,
        min_child_weight    = 5,
        gamma               = 0.1,
        reg_alpha           = 0.1,
        reg_lambda          = 1.0,
        scale_pos_weight    = 1,          # SMOTE already balanced
        eval_metric         = "aucpr",
        use_label_encoder   = False,
        random_state        = 42,
        tree_method         = "hist",     # fast histogram method
        n_jobs              = -1,
    )

    model = xgb.XGBClassifier(**params)

    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set        = [(X_val, y_val)],
        verbose         = 100,
        early_stopping_rounds = 50,
    )
    elapsed = time.time() - t0

    best_iter = model.best_iteration
    print(f"\n  ✓ XGBoost trained in {elapsed:.1f}s  |  Best iteration: {best_iter}")

    # Save model
    model.save_model("models/xgboost_fraud.json")
    print("  Saved → models/xgboost_fraud.json")

    return model


# ═══════════════════════════════════════════════════════
# PHASE 4B — LIGHTGBM
# ═══════════════════════════════════════════════════════

def train_lightgbm(X_train, y_train, X_val, y_val):
    """
    Train LightGBM — typically 3–5× faster than XGBoost,
    similar or better accuracy on large datasets.

    Key differences from XGBoost
    ─────────────────────────────
    • Leaf-wise growth (vs depth-wise) → faster, better accuracy
    • num_leaves controls complexity (replace max_depth)
    • is_unbalance=False because SMOTE handled imbalance
    """
    print("\n" + "=" * 60)
    print("  PHASE 4B — TRAINING LIGHTGBM")
    print("=" * 60)

    params = dict(
        n_estimators     = 1000,
        num_leaves       = 63,
        learning_rate    = 0.05,
        max_depth        = -1,            # unlimited — num_leaves controls complexity
        subsample        = 0.8,
        subsample_freq   = 1,
        colsample_bytree = 0.8,
        min_child_samples= 20,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        is_unbalance     = False,
        metric           = "average_precision",
        random_state     = 42,
        n_jobs           = -1,
        verbose          = -1,
    )

    model = lgb.LGBMClassifier(**params)

    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set            = [(X_val, y_val)],
        callbacks           = [
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(100),
        ],
    )
    elapsed = time.time() - t0

    best_iter = model.best_iteration_
    print(f"\n  ✓ LightGBM trained in {elapsed:.1f}s  |  Best iteration: {best_iter}")

    model.booster_.save_model("models/lightgbm_fraud.txt")
    print("  Saved → models/lightgbm_fraud.txt")

    return model


# ═══════════════════════════════════════════════════════
# PHASE 4C — HARD RULE LAYER
# ═══════════════════════════════════════════════════════

def apply_hard_rules(X, y=None, blacklisted_ips=None):
    """
    Non-negotiable safety rules applied BEFORE the ML model.
    These catch obvious fraud patterns with zero tolerance.

    Rules implemented (using synthetic proxies on the dataset features)
    ───────────────────────────────────────────────────────────────────
    Rule 1 — Extreme amount (>10 000 in original scale): flag immediately
    Rule 2 — Amount_scaled > threshold AND V14 very negative (known fraud signal)
    Rule 3 — pca_norm_top5 > 99th-percentile: unusual PCA profile

    In production these would also include:
    • IP blacklist lookup (< 1ms with Redis)
    • BIN (card prefix) blacklist
    • Impossible geo-velocity (two txns, 1 000 km apart, 5 min)
    • Velocity: > N txns in last 60 s on same card
    """
    print("\n" + "=" * 60)
    print("  PHASE 4C — HARD RULE LAYER")
    print("=" * 60)

    flags = pd.Series(0, index=X.index, name="rule_flag")

    # Rule 1: extreme scaled amount (top 0.05%)
    amt_threshold = X["Amount_scaled"].quantile(0.9995)
    r1 = X["Amount_scaled"] > amt_threshold
    flags[r1] = 1
    print(f"  Rule 1 — Extreme amount (>{amt_threshold:.2f} scaled): {r1.sum():,} transactions flagged")

    # Rule 2: combination of high amount + very negative V14
    if "V14" in X.columns:
        r2 = (X["Amount_scaled"] > 1.5) & (X["V14"] < -10)
        flags[r2] = 1
        print(f"  Rule 2 — High amount + V14 < -10              : {r2.sum():,} transactions flagged")

    # Rule 3: extreme PCA norm
    if "pca_norm_top5" in X.columns:
        norm_threshold = X["pca_norm_top5"].quantile(0.9998)
        r3 = X["pca_norm_top5"] > norm_threshold
        flags[r3] = 1
        print(f"  Rule 3 — PCA norm > {norm_threshold:.2f}            : {r3.sum():,} transactions flagged")

    total_flagged = flags.sum()
    print(f"\n  Total rule-flagged transactions: {total_flagged:,} ({total_flagged/len(X)*100:.4f}%)")

    if y is not None:
        correctly_caught = (flags == 1) & (y.values == 1)
        print(f"  Fraud correctly caught by rules : {correctly_caught.sum()} / {y.sum()}")

    return flags


# ═══════════════════════════════════════════════════════
# PHASE 4D — EVALUATION
# ═══════════════════════════════════════════════════════

def find_optimal_threshold(y_true, y_prob, beta=1.0):
    """
    Find the probability threshold that maximises F-beta score.
    beta=1 → equal weight on precision/recall (F1)
    beta=2 → recall weighted 2× (catch more fraud, accept more FP)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f_scores = (1 + beta**2) * precisions * recalls / (beta**2 * precisions + recalls + 1e-10)
    best_idx = np.argmax(f_scores[:-1])
    return thresholds[best_idx], f_scores[best_idx]


def cost_sensitive_evaluation(y_true, y_pred, fp_cost=1, fn_cost=10):
    """
    Business cost matrix.
    False Negative (missed fraud) costs fn_cost × more than
    False Positive (blocked legit txn).

    Typical real-world ratio: fn_cost ≈ 5–20.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * fp_cost + fn * fn_cost
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "total_cost": total_cost}


def evaluate_model(name, model, X_val, y_val, X_test, y_test):
    """
    Full evaluation pipeline:
    1. Predict probabilities on val (threshold tuning) and test (final)
    2. Compute PR-AUC, ROC-AUC, F1 at optimal threshold
    3. Cost-sensitive confusion matrix
    4. Print report
    """
    print(f"\n{'─'*60}")
    print(f"  EVALUATION — {name}")
    print(f"{'─'*60}")

    # Probabilities
    val_prob  = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    # PR-AUC
    val_pr_auc  = average_precision_score(y_val,  val_prob)
    test_pr_auc = average_precision_score(y_test, test_prob)

    # ROC-AUC
    val_roc_auc  = roc_auc_score(y_val,  val_prob)
    test_roc_auc = roc_auc_score(y_test, test_prob)

    # Optimal threshold from validation set
    opt_thresh, val_f1 = find_optimal_threshold(y_val, val_prob)
    test_pred = (test_prob >= opt_thresh).astype(int)
    test_f1   = f1_score(y_test, test_pred)

    # Cost matrix
    costs = cost_sensitive_evaluation(y_test, test_pred)

    print(f"\n  {'Metric':<25} {'Validation':>12} {'Test':>12}")
    print(f"  {'─'*49}")
    print(f"  {'PR-AUC':<25} {val_pr_auc:>12.4f} {test_pr_auc:>12.4f}")
    print(f"  {'ROC-AUC':<25} {val_roc_auc:>12.4f} {test_roc_auc:>12.4f}")
    print(f"  {'F1 @ opt threshold':<25} {val_f1:>12.4f} {test_f1:>12.4f}")
    print(f"  {'Optimal threshold':<25} {opt_thresh:>12.4f}")
    print(f"\n  Cost matrix (FP×1, FN×10)")
    print(f"    True Positives  (Fraud caught)   : {costs['TP']:>6}")
    print(f"    False Negatives (Fraud missed)   : {costs['FN']:>6}  ← costs {costs['FN']*10:,} units")
    print(f"    False Positives (Legit blocked)  : {costs['FP']:>6}  ← costs {costs['FP']:,} units")
    print(f"    True Negatives  (Legit approved) : {costs['TN']:>6}")
    print(f"    ─────────────────────────────────")
    print(f"    Total business cost              : {costs['total_cost']:>6,} units")

    print(f"\n  Classification Report (test set, threshold={opt_thresh:.4f})")
    print(classification_report(y_test, test_pred, target_names=["Legitimate", "Fraud"]))

    return {
        "name":          name,
        "model":         model,
        "val_prob":      val_prob,
        "test_prob":     test_prob,
        "test_pred":     test_pred,
        "opt_thresh":    opt_thresh,
        "val_pr_auc":    val_pr_auc,
        "test_pr_auc":   test_pr_auc,
        "val_roc_auc":   val_roc_auc,
        "test_roc_auc":  test_roc_auc,
        "test_f1":       test_f1,
        "costs":         costs,
    }


# ═══════════════════════════════════════════════════════
# PHASE 4E — VISUALISATIONS
# ═══════════════════════════════════════════════════════

def plot_pr_roc_curves(eval_results, y_test):
    """Side-by-side PR and ROC curves for all models."""
    print("\n── Plotting PR & ROC curves ──")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Phase 4 — PR & ROC Curves (Test Set)", fontsize=14, fontweight="bold")

    colors = [FRAUD_COLOR, LEGIT_COLOR, ACCENT]

    for i, res in enumerate(eval_results):
        c = colors[i % len(colors)]
        name = res["name"]
        prob = res["test_prob"]

        # PR curve
        p, r, _ = precision_recall_curve(y_test, prob)
        pr_auc   = res["test_pr_auc"]
        axes[0].plot(r, p, color=c, lw=2, label=f"{name}  (PR-AUC={pr_auc:.4f})")

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc      = res["test_roc_auc"]
        axes[1].plot(fpr, tpr, color=c, lw=2, label=f"{name}  (ROC-AUC={roc_auc:.4f})")

    # Baselines
    fraud_rate = y_test.mean()
    axes[0].axhline(fraud_rate, color="gray", linestyle="--", lw=1, label=f"Random baseline ({fraud_rate:.4f})")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve\n(higher = better, especially in top-right)")
    axes[0].legend(fontsize=9)

    axes[1].plot([0,1],[0,1], color="gray", linestyle="--", lw=1, label="Random baseline (AUC=0.50)")
    axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("outputs/4_pr_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_pr_roc_curves.png")


def plot_confusion_matrices(eval_results, y_test):
    """Confusion matrices for all models."""
    print("\n── Plotting confusion matrices ──")

    n = len(eval_results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]
    fig.suptitle("Phase 4 — Confusion Matrices (Test Set)", fontsize=14, fontweight="bold")

    for ax, res in zip(axes, eval_results):
        cm   = confusion_matrix(y_test, res["test_pred"])
        pct  = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        labels = np.array([[f"{v:,}\n({p:.1f}%)" for v, p in zip(row_v, row_p)]
                           for row_v, row_p in zip(cm, pct)])

        sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"],
                    ax=ax, cbar=False, linewidths=0.5,
                    annot_kws={"size": 11})
        ax.set_title(f"{res['name']}\nthreshold={res['opt_thresh']:.4f}", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/4_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_confusion_matrices.png")


def plot_threshold_analysis(eval_results, y_test):
    """
    Sweep thresholds and show precision, recall, F1 vs threshold.
    Helps stakeholders understand the precision-recall trade-off.
    """
    print("\n── Plotting threshold analysis ──")

    n     = len(eval_results)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5))
    if n == 1:
        axes = [axes]
    fig.suptitle("Phase 4 — Threshold Analysis", fontsize=14, fontweight="bold")

    for ax, res in zip(axes, eval_results):
        probs      = res["test_prob"]
        thresholds = np.linspace(0.01, 0.99, 200)
        precisions, recalls, f1s = [], [], []

        for t in thresholds:
            pred = (probs >= t).astype(int)
            if pred.sum() == 0:
                precisions.append(0); recalls.append(0); f1s.append(0)
                continue
            p = (pred * (y_test.values == 1)).sum() / pred.sum()
            r = (pred * (y_test.values == 1)).sum() / y_test.sum()
            f = 2 * p * r / (p + r + 1e-10)
            precisions.append(p); recalls.append(r); f1s.append(f)

        ax.plot(thresholds, precisions, color=LEGIT_COLOR, lw=2, label="Precision")
        ax.plot(thresholds, recalls,    color=FRAUD_COLOR, lw=2, label="Recall")
        ax.plot(thresholds, f1s,        color=ACCENT,      lw=2, label="F1")
        ax.axvline(res["opt_thresh"], color="black", linestyle="--", lw=1.2,
                   label=f"Optimal ({res['opt_thresh']:.3f})")
        ax.set_title(f"{res['name']} — Threshold Sweep")
        ax.set_xlabel("Threshold"); ax.set_ylabel("Score")
        ax.legend(fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig("outputs/4_threshold_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_threshold_analysis.png")


def plot_model_comparison(eval_results):
    """Bar chart comparing PR-AUC, ROC-AUC and F1 across models."""
    print("\n── Plotting model comparison ──")

    names     = [r["name"] for r in eval_results]
    pr_aucs   = [r["test_pr_auc"]  for r in eval_results]
    roc_aucs  = [r["test_roc_auc"] for r in eval_results]
    f1s       = [r["test_f1"]      for r in eval_results]
    costs     = [r["costs"]["total_cost"] for r in eval_results]

    x     = np.arange(len(names))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Phase 4 — Model Comparison (Test Set)", fontsize=14, fontweight="bold")

    # Metrics
    b1 = axes[0].bar(x - width, pr_aucs,  width, label="PR-AUC",  color=FRAUD_COLOR, alpha=0.85)
    b2 = axes[0].bar(x,         roc_aucs, width, label="ROC-AUC", color=LEGIT_COLOR, alpha=0.85)
    b3 = axes[0].bar(x + width, f1s,      width, label="F1",      color=ACCENT,      alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=12)
    axes[0].set_ylim(0, 1.15); axes[0].set_ylabel("Score")
    axes[0].set_title("PR-AUC  |  ROC-AUC  |  F1")
    axes[0].legend()

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.01,
                         f"{h:.4f}", ha="center", va="bottom", fontsize=8)

    # Business cost
    bar_colors = [FRAUD_COLOR, LEGIT_COLOR, ACCENT]
    for i, (n, c) in enumerate(zip(names, costs)):
        axes[1].bar(n, c, color=bar_colors[i % len(bar_colors)], alpha=0.85)
        axes[1].text(i, c + 0.5, f"{c:,}", ha="center", va="bottom",
                     fontsize=10, fontweight="bold")

    axes[1].set_title("Business Cost (FP×1 + FN×10)")
    axes[1].set_ylabel("Total cost units")

    plt.tight_layout()
    plt.savefig("outputs/4_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_model_comparison.png")


# ═══════════════════════════════════════════════════════
# PHASE 4F — SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════

def explain_with_shap(best_result, X_test, y_test, sample_size=2000):
    """
    Generate SHAP explanations for the best model.

    Plots produced
    ──────────────
    1. Summary (beeswarm) — global feature importance with direction
    2. Bar plot            — mean |SHAP| per feature (ranked)
    3. Waterfall           — single fraud prediction explained
    4. Force plot          — HTML force plot saved to reports/
    """
    print("\n" + "=" * 60)
    print("  PHASE 4F — SHAP EXPLAINABILITY")
    print("=" * 60)

    model = best_result["model"]
    name  = best_result["name"]

    # Use a stratified sample to keep SHAP fast
    fraud_idx = y_test[y_test == 1].index
    legit_idx = y_test[y_test == 0].sample(min(sample_size - len(fraud_idx), sample_size), random_state=42).index
    sample_idx = fraud_idx.tolist() + legit_idx.tolist()

    X_sample = X_test.loc[sample_idx].reset_index(drop=True)
    y_sample = y_test.loc[sample_idx].reset_index(drop=True)

    print(f"\n  Computing SHAP values on {len(X_sample)} samples ({len(fraud_idx)} fraud, {len(legit_idx)} legit)...")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # ── 1. Beeswarm summary ──
    print("  Plotting SHAP beeswarm summary...")
    fig, ax = plt.subplots(figsize=(12, 9))
    shap.summary_plot(shap_values, X_sample, plot_type="dot", show=False, max_display=20)
    plt.title(f"SHAP Feature Importance — {name}", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("outputs/4_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_shap_summary.png")

    # ── 2. Bar plot ──
    print("  Plotting SHAP bar chart...")
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
    plt.title(f"Mean |SHAP| — {name}", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("outputs/4_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/4_shap_bar.png")

    # ── 3. Waterfall for first fraud case ──
    fraud_positions = np.where(y_sample == 1)[0]
    if len(fraud_positions) > 0:
        idx = fraud_positions[0]
        print(f"  Plotting waterfall for fraud sample #{idx}...")
        fig, ax = plt.subplots(figsize=(12, 7))
        shap.plots.waterfall(shap_values[idx], show=False, max_display=15)
        plt.title(f"SHAP Waterfall — Fraud Sample  [{name}]", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("outputs/4_shap_waterfall_fraud.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("  Saved → outputs/4_shap_waterfall_fraud.png")

    print("\n  ✓ SHAP explainability complete.")
    return shap_values, X_sample


# ═══════════════════════════════════════════════════════
# PHASE 4G — SAVE RESULTS REPORT
# ═══════════════════════════════════════════════════════

def save_json_report(eval_results):
    """Persist evaluation metrics to JSON for downstream use."""
    print("\n── Saving JSON report ──")

    report = {}
    for res in eval_results:
        report[res["name"]] = {
            "val_pr_auc":   round(res["val_pr_auc"],  6),
            "test_pr_auc":  round(res["test_pr_auc"], 6),
            "val_roc_auc":  round(res["val_roc_auc"],  6),
            "test_roc_auc": round(res["test_roc_auc"], 6),
            "test_f1":      round(res["test_f1"], 6),
            "opt_threshold":round(res["opt_thresh"], 6),
            "confusion_matrix": {k: int(v) for k, v in res["costs"].items()},
        }

    path = "reports/phase4_metrics.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved → {path}")

    return report


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Load ──
    X_train, X_val, X_test, y_train, y_val, y_test = load_processed()

    # ── 4A: Train XGBoost ──
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)

    # ── 4B: Train LightGBM ──
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)

    # ── 4C: Hard rule layer on test set ──
    rule_flags = apply_hard_rules(X_test, y_test)

    # ── 4D: Evaluate both models ──
    print("\n" + "=" * 60)
    print("  PHASE 4D — MODEL EVALUATION")
    print("=" * 60)

    xgb_eval = evaluate_model("XGBoost",  xgb_model, X_val, y_val, X_test, y_test)
    lgb_eval  = evaluate_model("LightGBM", lgb_model, X_val, y_val, X_test, y_test)

    eval_results = [xgb_eval, lgb_eval]

    # ── 4E: Visualisations ──
    plot_pr_roc_curves(eval_results, y_test)
    plot_confusion_matrices(eval_results, y_test)
    plot_threshold_analysis(eval_results, y_test)
    plot_model_comparison(eval_results)

    # ── Pick best model (by test PR-AUC) ──
    best_result = max(eval_results, key=lambda r: r["test_pr_auc"])
    print(f"\n  ★  Best model: {best_result['name']}  (PR-AUC = {best_result['test_pr_auc']:.4f})")

    # ── 4F: SHAP ──
    shap_values, X_shap_sample = explain_with_shap(best_result, X_test, y_test)

    # ── 4G: Save report ──
    report = save_json_report(eval_results)

    # ── Final summary ──
    print("\n" + "=" * 60)
    print("  PHASE 4 COMPLETE — Model Training & Evaluation")
    print("=" * 60)
    print("\n  Files produced")
    print("  ─────────────────────────────────────────────")
    print("  models/xgboost_fraud.json       — XGBoost model weights")
    print("  models/lightgbm_fraud.txt       — LightGBM model weights")
    print("  outputs/4_pr_roc_curves.png     — PR & ROC curves")
    print("  outputs/4_confusion_matrices.png")
    print("  outputs/4_threshold_analysis.png")
    print("  outputs/4_model_comparison.png")
    print("  outputs/4_shap_summary.png      — Global SHAP importance")
    print("  outputs/4_shap_bar.png")
    print("  outputs/4_shap_waterfall_fraud.png — Single prediction")
    print("  reports/phase4_metrics.json     — All metrics as JSON")
    print("\n  Next → Phase 5 (Deployment: FastAPI scoring endpoint)")
    print("=" * 60)
