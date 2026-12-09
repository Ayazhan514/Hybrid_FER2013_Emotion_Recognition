
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT_DIR / "data" / "raw" / "fer2013.csv"
MODEL_PATH = ROOT_DIR / "models" / "deep_cnn.keras"
OUTPUT_DIR = ROOT_DIR / "reports" / "worst_errors"

CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    test_df = df[df["Usage"] == "PrivateTest"].copy()

    # Repeat the same filtering used during evaluation
    label_counts = test_df.groupby("pixels")["emotion"].nunique()
    conflicting_pixels = label_counts[label_counts > 1].index

    test_df = test_df[
        ~test_df["pixels"].isin(conflicting_pixels)
    ]

    test_df = test_df.drop_duplicates(
        subset="pixels",
        keep="first"
    ).reset_index(drop=True)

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
            raise ValueError(f"Invalid image at index {i}")

        X[i, :, :, 0] = pixels.reshape(48, 48) / 255.0

    y_true = test_df["emotion"].to_numpy(dtype=np.int64)

    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Predicting...")
    probabilities = model.predict(X, batch_size=64, verbose=1)

    y_pred = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    wrong_indices = np.where(y_true != y_pred)[0]

    # Select five most confident incorrect predictions
    sorted_indices = wrong_indices[
        np.argsort(confidence[wrong_indices])[::-1]
    ][:5]

    print("\nFIVE WORST ERRORS")

    for rank, index in enumerate(sorted_indices, start=1):
        true_label = CLASS_NAMES[y_true[index]]
        predicted_label = CLASS_NAMES[y_pred[index]]
        score = confidence[index]

        print(
            f"{rank}. Index={index} | "
            f"True={true_label} | "
            f"Predicted={predicted_label} | "
            f"Confidence={score:.4f}"
        )

        image = X[index].squeeze()

        plt.figure(figsize=(5, 5))
        plt.imshow(image, cmap="gray")
        plt.title(
            f"True: {true_label}\n"
            f"Predicted: {predicted_label}\n"
            f"Confidence: {score:.2%}"
        )
        plt.axis("off")

        output_path = OUTPUT_DIR / f"error_{rank}.png"

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )
        plt.close()

    print("\nImages saved to:", OUTPUT_DIR)
    print("VISUAL ERROR ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
