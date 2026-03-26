"""
=======================================================
  Credit Card Fraud Detection
  Phase 2: EDA + Feature Engineering
  Phase 3: Class Imbalance Handling
=======================================================
  Run AFTER fraud_data_pipeline.py
  Expects: splits/train.csv, splits/validation.csv, splits/test.csv
=======================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.combine import SMOTETomek
from collections import Counter
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)
os.makedirs("processed", exist_ok=True)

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


# ─────────────────────────────────────────────
# 0. LOAD SPLITS
# ─────────────────────────────────────────────

def load_splits():
    print("=" * 60)
    print("  LOADING SPLITS")
    print("=" * 60)

    train = pd.read_csv("splits/train.csv")
    val   = pd.read_csv("splits/validation.csv")
    test  = pd.read_csv("splits/test.csv")

    X_train = train.drop(columns=["Class"]); y_train = train["Class"]
    X_val   = val.drop(columns=["Class"]);   y_val   = val["Class"]
    X_test  = test.drop(columns=["Class"]);  y_test  = test["Class"]

    print(f"  Train      : {X_train.shape[0]:,} rows × {X_train.shape[1]} features")
    print(f"  Validation : {X_val.shape[0]:,} rows × {X_val.shape[1]} features")
    print(f"  Test       : {X_test.shape[0]:,} rows × {X_test.shape[1]} features")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ═══════════════════════════════════════════════════════
# PHASE 2 — EDA & FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────────
# 2.1  FRAUD vs LEGIT DISTRIBUTIONS
# ─────────────────────────────────────────────

def plot_amount_time_distributions(X_train, y_train):
    """
    Visualise how Amount_scaled and Time_scaled differ
    between fraudulent and legitimate transactions.
    """
    print("\n── 2.1  Plotting Amount & Time distributions ──")

    df = X_train.copy()
    df["Class"] = y_train.values
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Phase 2 — Amount & Time: Fraud vs Legitimate", fontsize=14, fontweight="bold")

    # Amount distribution — fraud
    axes[0, 0].hist(legit["Amount_scaled"], bins=80, color=LEGIT_COLOR, alpha=0.7, label="Legitimate", density=True)
    axes[0, 0].set_title("Amount (scaled) — Legitimate")
    axes[0, 0].set_xlabel("Scaled amount"); axes[0, 0].set_ylabel("Density")

    axes[0, 1].hist(fraud["Amount_scaled"], bins=80, color=FRAUD_COLOR, alpha=0.7, label="Fraud", density=True)
    axes[0, 1].set_title("Amount (scaled) — Fraud")
    axes[0, 1].set_xlabel("Scaled amount")

    # Time distribution overlay
    axes[1, 0].hist(legit["Time_scaled"], bins=80, color=LEGIT_COLOR, alpha=0.6, label="Legitimate", density=True)
    axes[1, 0].hist(fraud["Time_scaled"], bins=80, color=FRAUD_COLOR, alpha=0.6, label="Fraud",      density=True)
    axes[1, 0].set_title("Time (scaled) — Overlay")
    axes[1, 0].set_xlabel("Scaled time"); axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend()

    # Box plots side-by-side
    bp_data  = [legit["Amount_scaled"].values, fraud["Amount_scaled"].values]
    bp_parts = axes[1, 1].violinplot(bp_data, positions=[1, 2], showmedians=True)
    for pc, color in zip(bp_parts["bodies"], [LEGIT_COLOR, FRAUD_COLOR]):
        pc.set_facecolor(color); pc.set_alpha(0.7)
    axes[1, 1].set_xticks([1, 2]); axes[1, 1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1, 1].set_title("Amount violin plot")

    plt.tight_layout()
    plt.savefig("outputs/2_1_amount_time_dist.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/2_1_amount_time_dist.png")


# ─────────────────────────────────────────────
# 2.2  PCA FEATURE CORRELATIONS
# ─────────────────────────────────────────────

def plot_feature_correlations(X_train, y_train):
    """
    Show which V features (PCA components) are most
    correlated with the fraud label — key for feature selection.
    """
    print("\n── 2.2  Computing feature–label correlations ──")

    df = X_train.copy()
    df["Class"] = y_train.values

    v_cols = [c for c in X_train.columns if c.startswith("V")]
    correlations = df[v_cols + ["Amount_scaled", "Time_scaled"]].corrwith(df["Class"]).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Phase 2 — Feature Correlation with Fraud Label", fontsize=14, fontweight="bold")

    # Bar chart
    colors = [FRAUD_COLOR if c > 0 else LEGIT_COLOR for c in correlations.values]
    axes[0].barh(correlations.index, correlations.values, color=colors, alpha=0.8)
    axes[0].axvline(0, color="gray", linewidth=0.8, linestyle="--")
    axes[0].set_title("Pearson correlation with Class (1=Fraud)")
    axes[0].set_xlabel("Correlation coefficient")

    # Highlight top 10
    top_pos = correlations.nlargest(5)
    top_neg = correlations.nsmallest(5)
    top10   = pd.concat([top_neg, top_pos]).sort_values()
    colors10 = [FRAUD_COLOR if c > 0 else LEGIT_COLOR for c in top10.values]
    axes[1].barh(top10.index, top10.values, color=colors10, alpha=0.85)
    axes[1].axvline(0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].set_title("Top 10 most correlated features")
    axes[1].set_xlabel("Correlation coefficient")

    for ax in axes:
        for bar, val in zip(ax.patches, top10.values if ax == axes[1] else correlations.values):
            ax.text(val + (0.003 if val >= 0 else -0.003), bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)

    plt.tight_layout()
    plt.savefig("outputs/2_2_feature_correlations.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/2_2_feature_correlations.png")

    top_features = list(top10.index)
    print(f"\n  Top correlated features: {top_features}")
    return top_features


# ─────────────────────────────────────────────
# 2.3  PCA FEATURE DISTRIBUTIONS (fraud vs legit)
# ─────────────────────────────────────────────

def plot_top_feature_distributions(X_train, y_train, top_features):
    """
    KDE plots for the top correlated features —
    shows how well each feature separates classes.
    """
    print("\n── 2.3  Plotting top feature KDE distributions ──")

    df = X_train.copy()
    df["Class"] = y_train.values
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0]

    # Pick the 5 most negative and 5 most positive correlation features
    plot_feats = [f for f in top_features if f in X_train.columns][:10]
    n = len(plot_feats)
    cols = 5
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 3.5))
    fig.suptitle("Phase 2 — Feature Distributions: Fraud vs Legitimate", fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for i, feat in enumerate(plot_feats):
        ax = axes[i]
        legit[feat].plot.kde(ax=ax, color=LEGIT_COLOR, label="Legitimate", linewidth=2)
        fraud[feat].plot.kde(ax=ax, color=FRAUD_COLOR,  label="Fraud",       linewidth=2)
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.legend(fontsize=8)
        ax.set_xlim(legit[feat].quantile(0.01), legit[feat].quantile(0.99))

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig("outputs/2_3_top_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/2_3_top_feature_distributions.png")


# ─────────────────────────────────────────────
# 2.4  FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(X_train, X_val, X_test):
    """
    Create additional derived features on top of the PCA components.

    New features:
    ┌──────────────────────────┬─────────────────────────────────────────┐
    │ Feature                  │ Rationale                               │
    ├──────────────────────────┼─────────────────────────────────────────┤
    │ amount_log               │ Log-transform reduces right skew        │
    │ amount_x_v1..v4          │ Interaction: amount × top PCA features  │
    │ v1_v2_ratio              │ Ratio features capture non-linearity    │
    │ pca_norm_top5            │ L2 norm of top 5 fraud-correlated PCA   │
    │ amount_abs_scaled        │ Absolute scaled amount                  │
    └──────────────────────────┴─────────────────────────────────────────┘

    IMPORTANT: fit statistics only on train, transform val & test
    (prevents data leakage).
    """
    print("\n── 2.4  Engineering new features ──")

    def add_features(df):
        df = df.copy()

        # Log-transform of amount (already scaled, shift to positive)
        df["amount_log"] = np.log1p(np.abs(df["Amount_scaled"]))

        # Amount interactions with top PCA features
        for v in ["V1", "V2", "V3", "V4", "V10", "V14", "V17"]:
            if v in df.columns:
                df[f"amount_x_{v.lower()}"] = df["Amount_scaled"] * df[v]

        # Ratio of two highly discriminative PCA features
        if "V1" in df.columns and "V2" in df.columns:
            df["v1_v2_ratio"] = df["V1"] / (df["V2"] + 1e-9)

        # L2 norm of top fraud-correlated PCA features
        top_pca = [c for c in ["V17", "V14", "V12", "V10", "V16"] if c in df.columns]
        if top_pca:
            df["pca_norm_top5"] = np.linalg.norm(df[top_pca].values, axis=1)

        # Absolute scaled amount (captures large amounts regardless of sign)
        df["amount_abs"] = np.abs(df["Amount_scaled"])

        return df

    X_train_fe = add_features(X_train)
    X_val_fe   = add_features(X_val)
    X_test_fe  = add_features(X_test)

    new_cols = [c for c in X_train_fe.columns if c not in X_train.columns]
    print(f"  Original feature count : {X_train.shape[1]}")
    print(f"  New features added     : {len(new_cols)}")
    print(f"  Total features         : {X_train_fe.shape[1]}")
    print(f"  New columns: {new_cols}")

    return X_train_fe, X_val_fe, X_test_fe


# ═══════════════════════════════════════════════════════
# PHASE 3 — CLASS IMBALANCE HANDLING
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────────
# 3.1  COMPARE IMBALANCE STRATEGIES
# ─────────────────────────────────────────────

def apply_imbalance_strategies(X_train, y_train):
    """
    Apply three strategies and compare class distributions.
    Only applied to the TRAINING set. Val and test stay untouched.

    Strategies:
    ┌──────────────────┬──────────────────────────────────────────────────┐
    │ Strategy         │ What it does                                     │
    ├──────────────────┼──────────────────────────────────────────────────┤
    │ SMOTE            │ Synthesises new fraud samples via k-NN           │
    │ BorderlineSMOTE  │ Focuses synthesis near the decision boundary     │
    │ SMOTETomek       │ SMOTE oversampling + Tomek link undersampling     │
    │ Class weights    │ No resampling; model penalises fraud misses more  │
    └──────────────────┴──────────────────────────────────────────────────┘

    Recommended: start with SMOTE or class_weight for most models.
    """
    print("\n" + "=" * 60)
    print("  PHASE 3 — IMBALANCE HANDLING")
    print("=" * 60)

    original_dist = Counter(y_train)
    print(f"\n  Original distribution: {dict(original_dist)}")
    print(f"  Fraud ratio           : {original_dist[1]/sum(original_dist.values())*100:.4f}%")

    results = {}

    # ── Strategy 1: SMOTE ──
    print("\n  Applying SMOTE...")
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_sm, y_sm = sm.fit_resample(X_train, y_train)
    results["SMOTE"] = (X_sm, y_sm, Counter(y_sm))
    print(f"  SMOTE result: {dict(Counter(y_sm))}")

    # ── Strategy 2: BorderlineSMOTE ──
    print("  Applying BorderlineSMOTE...")
    bsm = BorderlineSMOTE(random_state=42, k_neighbors=5)
    X_bsm, y_bsm = bsm.fit_resample(X_train, y_train)
    results["BorderlineSMOTE"] = (X_bsm, y_bsm, Counter(y_bsm))
    print(f"  BorderlineSMOTE result: {dict(Counter(y_bsm))}")

    # ── Strategy 3: SMOTETomek ──
    print("  Applying SMOTETomek (slower, be patient)...")
    smt = SMOTETomek(random_state=42)
    X_smt, y_smt = smt.fit_resample(X_train, y_train)
    results["SMOTETomek"] = (X_smt, y_smt, Counter(y_smt))
    print(f"  SMOTETomek result: {dict(Counter(y_smt))}")

    # ── Strategy 4: Class weights (no resampling) ──
    total   = len(y_train)
    n_legit = (y_train == 0).sum()
    n_fraud = (y_train == 1).sum()
    class_weights = {0: total / (2 * n_legit), 1: total / (2 * n_fraud)}
    print(f"\n  Class weights (for model parameter): {class_weights}")
    results["ClassWeights"] = class_weights

    return results


# ─────────────────────────────────────────────
# 3.2  VISUALISE STRATEGIES
# ─────────────────────────────────────────────

def plot_imbalance_comparison(results, y_train_original):
    print("\n── 3.2  Visualising imbalance strategies ──")

    original_dist = Counter(y_train_original)
    strategy_names = ["Original", "SMOTE", "BorderlineSMOTE", "SMOTETomek"]
    distributions  = [original_dist] + [results[k][2] for k in ["SMOTE", "BorderlineSMOTE", "SMOTETomek"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Phase 3 — Class Imbalance Strategies Compared", fontsize=14, fontweight="bold")

    # Left: absolute counts
    x        = np.arange(len(strategy_names))
    width    = 0.35
    legit_c  = [d[0] for d in distributions]
    fraud_c  = [d[1] for d in distributions]

    b1 = axes[0].bar(x - width/2, legit_c, width, label="Legitimate", color=LEGIT_COLOR, alpha=0.85)
    b2 = axes[0].bar(x + width/2, fraud_c, width, label="Fraud",       color=FRAUD_COLOR, alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(strategy_names, rotation=15)
    axes[0].set_title("Absolute sample counts"); axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[0].legend()

    for bar in b2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 500,
                     f"{int(h):,}", ha="center", va="bottom", fontsize=8, color=FRAUD_COLOR)

    # Right: fraud percentage
    fraud_pcts = [d[1] / sum(d.values()) * 100 for d in distributions]
    bar_colors = [LEGIT_COLOR, FRAUD_COLOR, ACCENT, "#2CA02C"]
    bars = axes[1].bar(strategy_names, fraud_pcts, color=bar_colors, alpha=0.8, width=0.5)
    axes[1].set_title("Fraud % after resampling"); axes[1].set_ylabel("Fraud %")
    axes[1].axhline(50, color="gray", linestyle="--", linewidth=0.8, label="50% (perfect balance)")
    axes[1].legend(fontsize=9)

    for bar, pct in zip(bars, fraud_pcts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{pct:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("outputs/3_2_imbalance_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/3_2_imbalance_comparison.png")


# ─────────────────────────────────────────────
# 3.3  SELECT BEST STRATEGY & SAVE
# ─────────────────────────────────────────────

def save_processed_sets(results, X_train_fe, X_val_fe, X_test_fe, y_val, y_test):
    """
    Save the SMOTE-resampled training set + untouched val/test.
    SMOTE is the recommended default — best balance of speed and quality.
    Swap to BorderlineSMOTE or SMOTETomek if your model under-performs.
    """
    print("\n── 3.3  Saving processed datasets ──")

    # ── SMOTE training set ──
    X_sm, y_sm, _ = results["SMOTE"]
    X_sm_df        = pd.DataFrame(X_sm, columns=X_train_fe.columns)
    train_smote    = pd.concat([X_sm_df, y_sm.reset_index(drop=True).rename("Class")], axis=1)
    train_smote.to_csv("processed/train_smote.csv", index=False)

    # ── Val and test (unchanged) ──
    val_df  = pd.concat([X_val_fe.reset_index(drop=True),  y_val.reset_index(drop=True).rename("Class")],  axis=1)
    test_df = pd.concat([X_test_fe.reset_index(drop=True), y_test.reset_index(drop=True).rename("Class")], axis=1)
    val_df.to_csv("processed/validation.csv",  index=False)
    test_df.to_csv("processed/test.csv",        index=False)

    # ── Class weights for model training ──
    cw = results["ClassWeights"]
    print(f"  Saved → processed/train_smote.csv  ({len(train_smote):,} rows)")
    print(f"  Saved → processed/validation.csv   ({len(val_df):,} rows)")
    print(f"  Saved → processed/test.csv          ({len(test_df):,} rows)")
    print(f"\n  Class weights for model param: {cw}")
    print("  (Pass as: XGBClassifier(scale_pos_weight=cw[1]/cw[0]))")

    return cw


# ─────────────────────────────────────────────
# 3.4  FINAL SUMMARY CHART
# ─────────────────────────────────────────────

def plot_final_summary(X_train_fe, results, X_val_fe, X_test_fe, y_val, y_test):
    print("\n── 3.4  Final pipeline summary ──")

    X_sm, y_sm, dist_sm = results["SMOTE"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Final Processed Dataset Overview", fontsize=14, fontweight="bold")

    # Train SMOTE
    axes[0].pie([dist_sm[0], dist_sm[1]],
                labels=["Legitimate", "Fraud"],
                colors=[LEGIT_COLOR, FRAUD_COLOR],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title(f"Train (SMOTE)\n{sum(dist_sm.values()):,} samples")

    # Val
    val_dist = Counter(y_val)
    axes[1].pie([val_dist[0], val_dist[1]],
                labels=["Legitimate", "Fraud"],
                colors=[LEGIT_COLOR, FRAUD_COLOR],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title(f"Validation (untouched)\n{len(y_val):,} samples")

    # Test
    test_dist = Counter(y_test)
    axes[2].pie([test_dist[0], test_dist[1]],
                labels=["Legitimate", "Fraud"],
                colors=[LEGIT_COLOR, FRAUD_COLOR],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[2].set_title(f"Test (untouched)\n{len(y_test):,} samples")

    plt.tight_layout()
    plt.savefig("outputs/3_4_final_summary.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved → outputs/3_4_final_summary.png")


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Load ──
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # ── Phase 2: EDA ──
    print("\n" + "=" * 60)
    print("  PHASE 2 — EDA & FEATURE ENGINEERING")
    print("=" * 60)

    plot_amount_time_distributions(X_train, y_train)
    top_features = plot_feature_correlations(X_train, y_train)
    plot_top_feature_distributions(X_train, y_train, top_features)

    # ── Phase 2: Feature Engineering ──
    X_train_fe, X_val_fe, X_test_fe = engineer_features(X_train, X_val, X_test)

    # ── Phase 3: Imbalance Handling ──
    results = apply_imbalance_strategies(X_train_fe, y_train)
    plot_imbalance_comparison(results, y_train)

    # ── Save processed sets ──
    class_weights = save_processed_sets(
        results, X_train_fe, X_val_fe, X_test_fe, y_val, y_test
    )

    # ── Final summary ──
    plot_final_summary(X_train_fe, results, X_val_fe, X_test_fe, y_val, y_test)

    print("\n" + "=" * 60)
    print("  PHASE 2 & 3 COMPLETE")
    print("  Ready for Phase 4 — Model Training")
    print("  Files in processed/ folder:")
    print("    train_smote.csv  — SMOTE-balanced training set")
    print("    validation.csv   — real distribution, untouched")
    print("    test.csv         — real distribution, untouched")
    print("=" * 60)
