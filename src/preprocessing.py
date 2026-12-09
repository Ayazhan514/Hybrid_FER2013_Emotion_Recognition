from pathlib import Path

import numpy as np
import pandas as pd


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "fer2013.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "fer2013_processed.npz"

IMAGE_SIZE = 48
NUM_CLASSES = 7

EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


def load_dataset():
    """Load the original FER-2013 CSV dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"emotion", "pixels", "Usage"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Required columns are missing: {required_columns}"
        )

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df["emotion"].isin(range(NUM_CLASSES)).all():
        raise ValueError("Invalid emotion labels detected.")

    print("Original dataset loaded:", df.shape)

    return df


def convert_images(pixel_series):
    """Convert pixel strings into 48x48 grayscale images."""

    images = []

    for index, pixel_string in enumerate(pixel_series):
        pixels = np.fromstring(
            pixel_string,
            sep=" ",
            dtype=np.uint8
        )

        if len(pixels) != IMAGE_SIZE * IMAGE_SIZE:
            raise ValueError(
                f"Invalid image size at row {index}: {len(pixels)}"
            )

        image = pixels.reshape(
            IMAGE_SIZE,
            IMAGE_SIZE,
            1
        )

        images.append(image)

    return np.stack(images)


def preprocess_split(df, split_name):
    """Prepare one official dataset split."""

    subset = df[df["Usage"] == split_name].copy()

    X = convert_images(subset["pixels"])

    y = subset["emotion"].to_numpy(dtype=np.int64)

    print(f"\n{split_name}")
    print("Images shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Image data type:", X.dtype)
    print("Pixel range:", X.min(), "-", X.max())

    return X, y


def normalize_images(images):
    """Normalize pixel values to the [0, 1] range."""

    return images.astype(np.float32) / 255.0


def main():
    print("=" * 60)
    print("FER-2013 DATA PREPROCESSING")
    print("=" * 60)

    df = load_dataset()

    # Keep the official dataset splits separate.
    X_train, y_train = preprocess_split(df, "Training")

    X_public, y_public = preprocess_split(df, "PublicTest")

    X_private, y_private = preprocess_split(df, "PrivateTest")

    # Normalize image values.
    X_train = normalize_images(X_train)
    X_public = normalize_images(X_public)
    X_private = normalize_images(X_private)

    print("\nNORMALIZATION CHECK")
    print("Training range:", X_train.min(), "-", X_train.max())
    print("PublicTest range:", X_public.min(), "-", X_public.max())
    print("PrivateTest range:", X_private.min(), "-", X_private.max())

    # Save processed arrays.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X_train=X_train,
        y_train=y_train,
        X_public=X_public,
        y_public=y_public,
        X_private=X_private,
        y_private=y_private
    )

    print("\nSAVED PROCESSED DATASET")
    print("Path:", OUTPUT_PATH)

    # Final validation.
    assert X_train.shape[1:] == (48, 48, 1)
    assert X_public.shape[1:] == (48, 48, 1)
    assert X_private.shape[1:] == (48, 48, 1)

    assert X_train.min() >= 0.0
    assert X_train.max() <= 1.0

    assert set(np.unique(y_train)).issubset(range(NUM_CLASSES))

    print("\nPREPROCESSING VALIDATION: PASSED")
    print("All images have shape 48x48x1.")
    print("Pixel values are normalized to [0, 1].")
    print("Seven emotion classes are supported.")


if __name__ == "__main__":
    main()
