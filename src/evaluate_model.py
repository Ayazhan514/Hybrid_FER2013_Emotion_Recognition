
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)


ROOT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT_DIR / "data" / "raw" / "fer2013.csv"
MODEL_PATH = ROOT_DIR / "models" / "deep_cnn.keras"

REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]


def load_test_data():
    print("Loading FER2013 dataset...")

    df = pd.read_csv(CSV_PATH)

    test_df = df[df["Usage"] == "PrivateTest"].copy()

    print("Original PrivateTest records:", len(test_df))

    # Remove images that have conflicting labels
    label_counts = test_df.groupby("pixels")["emotion"].nunique()
    conflicting_pixels = label_counts[label_counts > 1].index

    test_df = test_df[
        ~test_df["pixels"].isin(conflicting_pixels)
    ]

    # Keep one record per unique image
    test_df = test_df.drop_duplicates(
        subset="pixels",
        keep="first"
    )

    print("Conflicting images removed:", len(conflicting_pixels))
    print("Unique test images:", len(test_df))

    X = np.zeros(
        (len(test_df), 48, 48, 1),
        dtype=np.float32
    )

    for i, pixel_string in enumerate(test_df["pixels"]):
        pixels = np.fromstring(
            pixel_string,
            sep=" ",
            dtype=np.uint8
        )

        if len(pixels) != 2304:
            raise ValueError(
                f"Invalid image size at row {i}: {len(pixels)}"
            )

        X[i, :, :, 0] = pixels.reshape(48, 48) / 255.0

    y = test_df["emotion"].to_numpy(dtype=np.int64)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


def evaluate_model():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    X_test, y_test = load_test_data()

    print("\nLoading Deep CNN model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nRunning predictions...")

    probabilities = model.predict(
        X_test,
        batch_size=64,
        verbose=1
    )

    y_pred = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 55)
    print("PRIVATE TEST RESULTS - DEEP CNN")
    print("=" * 55)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(7)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(7)),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=list(range(7))
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title("Deep CNN - Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()

    confusion_path = FIGURE_DIR / "07_deep_cnn_confusion_matrix.png"

    plt.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save five high-confidence incorrect predictions
    errors = []

    wrong_indices = np.where(y_test != y_pred)[0]

    for i in wrong_indices:
        errors.append({
            "sample_index": int(i),
            "true_label": CLASS_NAMES[y_test[i]],
            "predicted_label": CLASS_NAMES[y_pred[i]],
            "confidence": float(confidence[i]),
            "correct_probability": float(probabilities[i][y_test[i]])
        })

    errors_df = pd.DataFrame(errors)

    if not errors_df.empty:
        errors_df = errors_df.sort_values(
            by="confidence",
            ascending=False
        ).head(5)

    errors_path = REPORT_DIR / "five_worst_errors.csv"
    errors_df.to_csv(errors_path, index=False)

    # Save metrics
    results = {
        "model": "deep_cnn",
        "test_dataset": "PrivateTest",
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }

    results_path = REPORT_DIR / "deep_cnn_test_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSaved files:")
    print(confusion_path)
    print(errors_path)
    print(results_path)

    print("\nMODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    evaluate_model()
