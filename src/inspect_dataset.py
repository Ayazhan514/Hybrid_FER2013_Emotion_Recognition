from pathlib import Path

import pandas as pd

# Dataset path
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "fer2013.csv"

# Emotion labels
EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

def inspect_dataset():
    print("=" * 60)
    print("FER-2013 DATASET INSPECTION")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("\n1. DATASET INFORMATION")
    print("-" * 40)
    print("File:", DATA_PATH)
    print("Shape:", df.shape)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    print("\n2. DATA TYPES")
    print("-" * 40)
    print(df.dtypes)

    print("\n3. MISSING VALUES")
    print("-" * 40)
    print(df.isnull().sum())

    print("\n4. EMOTION DISTRIBUTION")
    print("-" * 40)
    distribution = df["emotion"].value_counts().sort_index()

    for emotion_id, count in distribution.items():
        emotion_name = EMOTION_LABELS.get(
            int(emotion_id), "Unknown"
        )
        print(f"{emotion_id} - {emotion_name}: {count}")

    print("\n5. DATA USAGE DISTRIBUTION")
    print("-" * 40)
    print(df["Usage"].value_counts())

    print("\n6. IMAGE PIXEL VALIDATION")
    print("-" * 40)

    pixel_lengths = df["pixels"].dropna().apply(
        lambda value: len(str(value).split())
    )

    print("Expected pixels per image: 2304")
    print("Minimum pixel count:", pixel_lengths.min())
    print("Maximum pixel count:", pixel_lengths.max())
    print("Invalid images:", (pixel_lengths != 2304).sum())

    print("\n7. DUPLICATE ROWS")
    print("-" * 40)
    print("Duplicates:", df.duplicated().sum())

    print("\n8. FINAL CHECK")
    print("-" * 40)

    if len(df) > 0 and set(df.columns) >= {
        "emotion", "pixels", "Usage"
    }:
        print("DATASET STRUCTURE: PASSED")
    else:
        print("DATASET STRUCTURE: FAILED")

    print("\nInspection completed.")

if __name__ == "__main__":
    inspect_dataset()
