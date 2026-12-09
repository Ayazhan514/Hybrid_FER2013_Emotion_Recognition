from pathlib import Path
import json
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score

from cnn_models import (
    build_basic_cnn,
    build_deep_cnn,
    build_regularized_cnn,
    compile_model
)


ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "raw" / "fer2013.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

EMOTION_NAMES = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

IMAGE_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 15
RANDOM_STATE = 42


def load_leakage_safe_training_data():
    """Remove training images that overlap with official test splits."""

    print("\n1. LOADING ORIGINAL DATASET")

    df = pd.read_csv(CSV_PATH)

    train_df = df[df["Usage"] == "Training"].copy()
    test_df = df[df["Usage"].isin(
        ["PublicTest", "PrivateTest"]
    )].copy()

    print("Original training records:", len(train_df))
    print("Official test records:", len(test_df))

    # Identify all images occurring in either official test split.
    test_pixels = set(test_df["pixels"].unique())

    # Remove training records whose images also occur in test data.
    train_df = train_df[
        ~train_df["pixels"].isin(test_pixels)
    ].copy()

    print(
        "Training records after test-overlap removal:",
        len(train_df)
    )

    # Remove images with conflicting labels inside the remaining
    # training data.
    label_counts = train_df.groupby("pixels")["emotion"].nunique()
    conflicting_pixels = set(
        label_counts[label_counts > 1].index
    )

    train_df = train_df[
        ~train_df["pixels"].isin(conflicting_pixels)
    ].copy()

    # Keep one record for each unique image.
    train_df = train_df.drop_duplicates(
        subset=["pixels"],
        keep="first"
    )

    print("Conflicting images removed:", len(conflicting_pixels))
    print("Unique training images:", len(train_df))

    if len(train_df) == 0:
        raise ValueError("No training images remain after filtering.")

    return train_df


def convert_pixels(pixel_series):
    """Convert FER-2013 pixel strings to normalized image arrays."""

    images = np.empty(
        (len(pixel_series), IMAGE_SIZE, IMAGE_SIZE, 1),
        dtype=np.float32
    )

    for i, pixel_string in enumerate(pixel_series):
        pixels = np.fromstring(
            pixel_string,
            sep=" ",
            dtype=np.uint8
        )

        if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
            raise ValueError(
                f"Invalid pixel count at row {i}: {pixels.size}"
            )

        images[i, :, :, 0] = pixels.reshape(
            IMAGE_SIZE, IMAGE_SIZE
        ) / 255.0

    return images


def prepare_data():
    """Prepare leakage-filtered train and validation data."""

    train_df = load_leakage_safe_training_data()

    X = convert_pixels(train_df["pixels"])
    y = train_df["emotion"].to_numpy(dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n2. DATA SPLIT")
    print("Training images:", X_train.shape)
    print("Validation images:", X_val.shape)

    # Compensate for class imbalance using training labels only.
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }

    print("\nClass weights:", class_weights)

    return X_train, X_val, y_train, y_val, class_weights


def train_one_model(
    model_name,
    model_builder,
    X_train,
    X_val,
    y_train,
    y_val,
    class_weights
):
    """Train one architecture and save its best checkpoint."""

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = compile_model(model_builder())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = MODEL_DIR / f"{model_name}.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Load the best checkpoint before calculating validation metrics.
    best_model = tf.keras.models.load_model(checkpoint_path)

    probabilities = best_model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    result = {
        "model": model_name,
        "best_epoch": int(
            np.argmin(history.history["val_loss"]) + 1
        ),
        "validation_accuracy": float(accuracy),
        "validation_macro_f1": float(macro_f1),
        "best_validation_loss": float(
            min(history.history["val_loss"])
        ),
        "saved_model": str(checkpoint_path.relative_to(ROOT_DIR))
    }

    print("\nVALIDATION RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Best epoch:", result["best_epoch"])
    print("Saved model:", checkpoint_path)

    del model, best_model, probabilities, predictions, history
    gc.collect()

    return result


def main():
    print("=" * 65)
    print("FER-2013 CNN MODEL TRAINING")
    print("=" * 65)

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH}"
        )

    X_train, X_val, y_train, y_val, class_weights = prepare_data()

    architectures = [
    ("basic_cnn", build_basic_cnn),
    ("deep_cnn", build_deep_cnn),
    ("regularized_cnn", build_regularized_cnn),
]
    results = []

    for model_name, model_builder in architectures:
        result = train_one_model(
            model_name,
            model_builder,
            X_train,
            X_val,
            y_train,
            y_val,
            class_weights
        )

        results.append(result)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = REPORT_DIR / "model_comparison.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    comparison = pd.DataFrame(results)
    print(
        comparison[
            [
                "model",
                "validation_accuracy",
                "validation_macro_f1",
                "best_epoch"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", results_path)
    print("CNN TRAINING COMPLETED")


if __name__ == "__main__":
    main()
