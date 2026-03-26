import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import Counter
import os
import warnings
warnings.filterwarnings("ignore")

def load_data(filepath="creditcard.csv"):
    """Load and do a quick sanity check on the raw dataset."""
    print("=" * 55)
    print("  LOADING DATA")
    print("=" * 55)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[ERROR] '{filepath}' not found.\n"
            "Please download the dataset from:\n"
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place creditcard.csv in this directory."
        )

    df = pd.read_csv(filepath)
    print(f"  Rows        : {df.shape[0]:,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    return df

def explore_data(df):
    """Print key statistics and class distribution."""
    print("\n" + "=" * 55)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    # Basic info
    print("\n── Column overview ──")
    print(df.dtypes.to_string())

    print("\n── Missing values ──")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found.")
    else:
        print(missing[missing > 0])

    # Class distribution
    fraud_count    = df["Class"].sum()
    legit_count    = len(df) - fraud_count
    fraud_pct      = fraud_count / len(df) * 100

    print("\n── Class distribution ──")
    print(f"  Legitimate transactions : {legit_count:,}  ({100 - fraud_pct:.4f}%)")
    print(f"  Fraudulent transactions : {fraud_count:,}   ({fraud_pct:.4f}%)")
    print(f"  Imbalance ratio         : {legit_count / fraud_count:.0f}:1  (legit:fraud)")

    # Amount statistics
    print("\n── Transaction amount stats ──")
    print(df["Amount"].describe().round(2).to_string())

    print("\n── Time range ──")
    print(f"  Min time: {df['Time'].min():.0f}s  |  Max time: {df['Time'].max():.0f}s")
    print(f"  (~{df['Time'].max() / 3600:.1f} hours of transaction data)")

    return fraud_count, legit_count, fraud_pct

def preprocess(df):
    """
    Scale 'Amount' and 'Time' columns.
    V1–V28 are already PCA-transformed by the dataset authors
    and do NOT need further scaling.
    """
    print("\n" + "=" * 55)
    print("  PREPROCESSING")
    print("=" * 55)

    scaler = StandardScaler()

    df = df.copy()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"]   = scaler.fit_transform(df[["Time"]])

    # Drop original unscaled columns
    df.drop(columns=["Amount", "Time"], inplace=True)

    print("  'Amount' and 'Time' scaled with StandardScaler.")
    print("  V1–V28 kept as-is (already PCA-transformed).")
    print(f"  Final feature count: {df.shape[1] - 1} features + 1 target (Class)")

    return df

def split_data(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """
    Split into three stratified sets:

        Train      : 70%  — model learns from this
        Validation : 15%  — hyperparameter tuning, early stopping
        Test       : 15%  — final unbiased evaluation (touch ONCE)

    stratify=y ensures fraud ratio is preserved in every split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9, \
        "Ratios must sum to 1.0"

    print("\n" + "=" * 55)
    print("  DATA SPLITTING  (stratified by fraud label)")
    print("=" * 55)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Step 1: carve out the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=y
    )

    # Step 2: split remainder into train and validation
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio_adjusted,
        random_state=random_state,
        stratify=y_temp
    )

    # Summary
    def split_summary(name, y_split):
        fraud = y_split.sum()
        total = len(y_split)
        print(f"  {name:<12}: {total:>7,} rows  |  Fraud: {fraud:>4}  ({fraud/total*100:.4f}%)")

    split_summary("Train",      y_train)
    split_summary("Validation", y_val)
    split_summary("Test",       y_test)
    print()
    print("  ✓ Fraud ratio preserved across all three splits.")

    return X_train, X_val, X_test, y_train, y_val, y_test

def save_splits(X_train, X_val, X_test, y_train, y_val, y_test, output_dir="splits"):
    """Save each split as a CSV for reproducibility."""
    os.makedirs(output_dir, exist_ok=True)

    splits = {
        "train":      (X_train, y_train),
        "validation": (X_val,   y_val),
        "test":       (X_test,  y_test),
    }

    print("\n" + "=" * 55)
    print("  SAVING SPLITS")
    print("=" * 55)

    for name, (X, y) in splits.items():
        path = os.path.join(output_dir, f"{name}.csv")
        pd.concat([X, y], axis=1).to_csv(path, index=False)
        print(f"  Saved → {path}  ({len(X):,} rows)")

    print("\n  All splits saved. Load them back with:")
    print("    train = pd.read_csv('splits/train.csv')")
    print("    val   = pd.read_csv('splits/validation.csv')")
    print("    test  = pd.read_csv('splits/test.csv')")

def visualize_splits(y_train, y_val, y_test, save_path="splits/split_distribution.png"):
    """
    Plot the class distribution across all three splits
    to confirm stratification worked correctly.
    """
    splits   = ["Train", "Validation", "Test"]
    y_splits = [y_train, y_val, y_test]

    fraud_pcts = [y.sum() / len(y) * 100 for y in y_splits]
    legit_pcts = [100 - p for p in fraud_pcts]
    totals     = [len(y) for y in y_splits]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Dataset Split Distribution", fontsize=14, fontweight="bold", y=1.02)

    colors = {"Legitimate": "#4C9BE8", "Fraud": "#E85D5D"}

    # Left: stacked bar of total counts
    ax1 = axes[0]
    legit_counts = [len(y) - y.sum() for y in y_splits]
    fraud_counts = [y.sum() for y in y_splits]

    bars_l = ax1.bar(splits, legit_counts, label="Legitimate", color=colors["Legitimate"], alpha=0.85)
    bars_f = ax1.bar(splits, fraud_counts, bottom=legit_counts, label="Fraud", color=colors["Fraud"], alpha=0.9)

    ax1.set_title("Transaction counts per split")
    ax1.set_ylabel("Count")
    ax1.legend()
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    for bar, total in zip(bars_l, totals):
        ax1.text(bar.get_x() + bar.get_width() / 2, total + 500,
                 f"n={total:,}", ha="center", va="bottom", fontsize=9)

    # Right: fraud % per split (should be nearly identical)
    ax2 = axes[1]
    bars = ax2.bar(splits, fraud_pcts, color=colors["Fraud"], alpha=0.8, width=0.4)
    ax2.set_title("Fraud % per split (should be equal)")
    ax2.set_ylabel("Fraud percentage (%)")
    ax2.set_ylim(0, max(fraud_pcts) * 2.5)

    for bar, pct in zip(bars, fraud_pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.005,
                 f"{pct:.4f}%", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Chart saved → {save_path}")
    plt.show()

if __name__ == "__main__":

    df = load_data("creditcard.csv")

    fraud_count, legit_count, fraud_pct = explore_data(df)

    df_processed = preprocess(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df_processed,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_state=42
    )

    save_splits(X_train, X_val, X_test, y_train, y_val, y_test)

    visualize_splits(y_train, y_val, y_test)

    print("\n" + "=" * 55)
    print("  PIPELINE COMPLETE — ready for Phase 2 (EDA + Features)")
    print("=" * 55)
