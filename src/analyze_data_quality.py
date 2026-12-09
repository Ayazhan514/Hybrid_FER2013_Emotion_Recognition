from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "fer2013.csv"

EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


def main():
    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("FER-2013 DATA QUALITY ANALYSIS")
    print("=" * 60)

    # 1. Class distribution
    print("\n1. EMOTION CLASS BALANCE")

    counts = df["emotion"].value_counts().sort_index()
    percentages = df["emotion"].value_counts(
        normalize=True
    ).sort_index() * 100

    for emotion_id in EMOTIONS:
        print(
            f"{EMOTIONS[emotion_id]:10s}: "
            f"{counts.get(emotion_id, 0):5d} "
            f"({percentages.get(emotion_id, 0):.2f}%)"
        )

    # 2. Dataset split
    print("\n2. DATASET SPLIT")
    print(df["Usage"].value_counts())

    # 3. Exact duplicate rows
    print("\n3. EXACT DUPLICATES")
    print("Duplicate rows:", df.duplicated().sum())

    # 4. Same image across different splits
    print("\n4. CROSS-SPLIT IMAGE DUPLICATES")

    image_splits = df.groupby("pixels")["Usage"].nunique()
    cross_split = image_splits[image_splits > 1]

    print("Unique images appearing in multiple splits:",
          len(cross_split))

    # 5. Pixel value range
    print("\n5. PIXEL VALUE RANGE")

    sample = df["pixels"].head(1000)

    pixel_values = [
        int(value)
        for row in sample
        for value in row.split()
    ]

    print("Minimum pixel value:", min(pixel_values))
    print("Maximum pixel value:", max(pixel_values))

    # 6. Label validation
    print("\n6. LABEL VALIDATION")

    invalid_labels = ~df["emotion"].isin(EMOTIONS.keys())
    print("Invalid emotion labels:", invalid_labels.sum())

    # 7. Summary
    print("\n7. SUMMARY")
    print("Total records:", len(df))
    print("Number of classes:", df["emotion"].nunique())
    print("Missing values:", df.isnull().sum().sum())

    print("\nDATA QUALITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
