
"""
STAGE 0 - Data preparation for RL + diffusion ECG classification.

Reads the Kaggle MIT-BIH CSV files, validates the data, creates a
stratified train/validation split, preserves the official test set,
and saves processed arrays and figures.

Run from the project root:
    python src/data_prep.py

For a code smoke test only:
    python src/data_prep.py --fake
"""

import sys
import argparse
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import config as C
from utils import save_json


def make_fake_csvs():
    """Create small artificial CSVs for testing code only."""
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, C.SIGNAL_LEN)

    def beats(class_id, n):
        centres = [0.25, 0.20, 0.30, 0.27, 0.22]
        widths = [0.02, 0.015, 0.06, 0.04, 0.03]

        centre = centres[class_id]
        width = widths[class_id]

        base = (
            np.exp(-((t - centre) ** 2) / (2 * width ** 2))
            + 0.3 * np.exp(-((t - centre - 0.3) ** 2) / 0.005)
        )

        x = (
            base[None, :]
            * rng.uniform(0.7, 1.0, (n, 1))
            + 0.03 * rng.standard_normal((n, C.SIGNAL_LEN))
        )

        x[:, int(C.SIGNAL_LEN * 0.8):] = 0.0
        return np.clip(x, 0, 1)

    datasets = [
        ("fake_mitbih_train.csv", [3000, 100, 300, 40, 300]),
        ("fake_mitbih_test.csv", [750, 25, 75, 10, 75]),
    ]

    for filename, class_counts in datasets:
        X = np.vstack([
            beats(class_id, n)
            for class_id, n in enumerate(class_counts)
        ])

        y = np.concatenate([
            np.full(n, class_id, dtype=np.int64)
            for class_id, n in enumerate(class_counts)
        ])

        output = np.column_stack([X, y])

        pd.DataFrame(output).to_csv(
            C.DATA_DIR / filename,
            header=False,
            index=False
        )

    print("Created artificial smoke-test CSV files.")
    print("Do not use fake data for research results.")


def load_csv(path, dataset_name="dataset"):
    """
    Load and validate one MIT-BIH CSV.

    Expected format:
        C.SIGNAL_LEN ECG signal columns + 1 label column.

    Rows with nonnumeric or missing signal/label values are removed
    and reported. Unexpected column counts or invalid class labels
    cause a clear error instead of silently corrupting the dataset.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    print(f"\nLoading {dataset_name}: {path}")

    # The Kaggle MIT-BIH files normally have no header.
    df = pd.read_csv(path, header=None, low_memory=False)

    print("Original CSV shape:", df.shape)

    expected_columns = C.SIGNAL_LEN + 1

    if df.shape[1] != expected_columns:
        raise ValueError(
            f"\nUnexpected CSV format in {path.name}.\n"
            f"Expected {expected_columns} columns "
            f"({C.SIGNAL_LEN} signal values + 1 label), "
            f"but found {df.shape[1]} columns.\n"
            "Check whether this is the correct MIT-BIH CSV file, "
            "whether it contains an extra index column, or whether "
            "the file has been exported in another format."
        )

    # Convert all columns to numeric safely.
    # Nonnumeric entries become NaN so they can be diagnosed.
    numeric_df = df.apply(pd.to_numeric, errors="coerce")

    signal_df = numeric_df.iloc[:, :C.SIGNAL_LEN]
    label_series = numeric_df.iloc[:, C.SIGNAL_LEN]

    # Valid labels must be finite, integer-valued and in range.
    labels = label_series.to_numpy(dtype=np.float64)

    valid_label = (
        np.isfinite(labels)
        & (labels >= 0)
        & (labels < C.NUM_CLASSES)
    )

    # Check integer-valued labels only where labels are finite.
    integer_label = np.zeros(len(labels), dtype=bool)
    finite_label = np.isfinite(labels)
    integer_label[finite_label] = (
        labels[finite_label]
        == np.floor(labels[finite_label])
    )

    valid_label &= integer_label

    # Every signal value must be numeric and finite.
    signals = signal_df.to_numpy(dtype=np.float64)

    valid_signal = np.isfinite(signals).all(axis=1)

    # Keep only rows with both valid signals and valid labels.
    valid_rows = valid_label & valid_signal

    removed_count = int((~valid_rows).sum())

    print("Rows with invalid labels:", int((~valid_label).sum()))
    print("Rows with invalid signals:", int((~valid_signal).sum()))
    print("Rows removed:", removed_count)

    if removed_count:
        print("First invalid row indices:", np.flatnonzero(~valid_rows)[:10])

    # Do not silently discard a large fraction of the dataset.
    if valid_rows.sum() == 0:
        raise ValueError(
            f"No valid rows remain in {path.name}. "
            "Check the CSV contents and label-column position."
        )

    removal_fraction = removed_count / len(df)

    if removal_fraction > 0.01:
        raise ValueError(
            f"{removal_fraction:.2%} of rows in {path.name} are invalid. "
            "More than 1% of the file would be discarded, so processing "
            "has stopped. Inspect the CSV before continuing."
        )

    X = signals[valid_rows].astype(np.float32)
    y = labels[valid_rows].astype(np.int64)

    # Final sanity checks
    if not np.isfinite(X).all():
        raise ValueError("Non-finite values remain in the signal matrix.")

    if np.any(y < 0) or np.any(y >= C.NUM_CLASSES):
        raise ValueError(f"Invalid class labels remain in {path.name}.")

    observed_labels, observed_counts = np.unique(y, return_counts=True)

    print("Clean signal shape:", X.shape)
    print("Clean label shape:", y.shape)
    print(
        "Observed class counts:",
        dict(zip(observed_labels.tolist(), observed_counts.tolist()))
    )

    # Ensure all configured classes are present.
    counts = np.bincount(y, minlength=C.NUM_CLASSES)

    missing_classes = np.flatnonzero(counts == 0)

    if len(missing_classes):
        raise ValueError(
            f"{path.name} has no samples for class IDs "
            f"{missing_classes.tolist()}. Check the source file."
        )

    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Create and process fake data for a smoke test only."
    )
    args = parser.parse_args()

    # Ensure output directories exist.
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.fake:
        make_fake_csvs()
        train_path = C.DATA_DIR / "fake_mitbih_train.csv"
        test_path = C.DATA_DIR / "fake_mitbih_test.csv"
    else:
        train_path = C.RAW_DIR / "mitbih_train.csv"
        test_path = C.RAW_DIR / "mitbih_test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "MIT-BIH CSV files were not found.\n"
            f"Training file expected at: {train_path}\n"
            f"Test file expected at: {test_path}\n"
            "Check RAW_DIR in config.py."
        )

    # Load the training CSV and the official test CSV independently.
    X_full, y_full = load_csv(train_path, "training dataset")
    X_test, y_test = load_csv(test_path, "official test dataset")

    # Stratified split: preserve class proportions.
    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=C.VAL_FRACTION,
        stratify=y_full,
        random_state=C.SEED
    )

    # Save processed arrays.
    processed_path = C.DATA_DIR / "processed.npz"

    np.savez_compressed(
        processed_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    # Compute class distributions.
    summary = {}

    for split_name, split_labels in [
        ("train", y_train),
        ("val", y_val),
        ("test", y_test)
    ]:
        counts = np.bincount(
            split_labels,
            minlength=C.NUM_CLASSES
        )

        summary[split_name] = {
            C.CLASS_NAMES[class_id]: int(counts[class_id])
            for class_id in range(C.NUM_CLASSES)
        }

    train_counts = np.bincount(
        y_train,
        minlength=C.NUM_CLASSES
    )

    summary["imbalance_ratio_N_to_rarest"] = float(
        train_counts.max() / train_counts.min()
    )

    save_json(
        summary,
        C.RESULTS_DIR / "class_distribution.json"
    )

    print("\n=============== CLASS COUNTS ===============")

    for split_name in ("train", "val", "test"):
        print(f"{split_name:5s}", summary[split_name])

    print(
        "Training imbalance ratio:",
        f"{summary['imbalance_ratio_N_to_rarest']:.1f}"
    )

    # Figure 1: class imbalance.
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        C.CLASS_NAMES,
        train_counts,
        color=["#888888"] + ["#c0392b"] * (C.NUM_CLASSES - 1)
    )

    ax.set_yscale("log")
    ax.set_xlabel("ECG class")
    ax.set_ylabel("Number of beats (log scale)")
    ax.set_title("Training-set class distribution")

    for class_id, value in enumerate(train_counts):
        ax.text(
            class_id,
            value,
            str(int(value)),
            ha="center",
            va="bottom",
            fontsize=8
        )

    fig.tight_layout()
    fig.savefig(
        C.FIG_DIR / "fig_class_distribution.png",
        dpi=200
    )
    plt.close(fig)

    # Figure 2: example real beats from the training split.
    fig, axes = plt.subplots(
        1,
        C.NUM_CLASSES,
        figsize=(15, 3),
        sharey=True
    )

    rng = np.random.default_rng(0)

    for class_id, ax in enumerate(axes):
        class_indices = np.flatnonzero(y_train == class_id)

        sample_size = min(5, len(class_indices))

        selected = rng.choice(
            class_indices,
            size=sample_size,
            replace=False
        )

        for index in selected:
            ax.plot(X_train[index], linewidth=0.8)

        ax.set_title(C.CLASS_NAMES[class_id])
        ax.set_xlabel("Sample index")

    axes[0].set_ylabel("Normalized amplitude")
    fig.suptitle("Example real ECG beats")
    fig.tight_layout()

    fig.savefig(
        C.FIG_DIR / "fig_real_examples.png",
        dpi=200
    )
    plt.close(fig)

    print("\nData preparation completed successfully.")
    print("Processed data:", processed_path.resolve())
    print("Class summary:", (C.RESULTS_DIR / "class_distribution.json").resolve())
    print("Figures:", C.FIG_DIR.resolve())


if __name__ == "__main__":
    main()
