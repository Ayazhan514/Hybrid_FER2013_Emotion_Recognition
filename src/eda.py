from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "fer2013.csv"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Emotion labels
EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

sns.set_theme(style="whitegrid")


def load_data():
    print("Loading FER-2013 dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))

    return df


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_emotion_distribution(df):
    plt.figure(figsize=(10, 6))

    counts = df["emotion"].map(EMOTIONS).value_counts()
    counts = counts.reindex(EMOTIONS.values())

    sns.barplot(x=counts.index, y=counts.values)

    plt.title("FER-2013 Emotion Class Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=30)

    save_plot("01_emotion_distribution.png")


def plot_usage_distribution(df):
    plt.figure(figsize=(8, 5))

    counts = df["Usage"].value_counts()

    plt.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Dataset Usage Distribution")

    save_plot("02_usage_distribution.png")


def plot_pixel_intensity_distribution(df):
    sample = df.sample(
        n=min(3000, len(df)),
        random_state=42
    )

    pixels = np.concatenate([
        np.fromstring(row, sep=" ", dtype=np.uint8)
        for row in sample["pixels"]
    ])

    plt.figure(figsize=(10, 6))

    sns.histplot(
        pixels,
        bins=50,
        kde=True
    )

    plt.title("Pixel Intensity Distribution")
    plt.xlabel("Pixel Intensity (0-255)")
    plt.ylabel("Frequency")

    save_plot("03_pixel_intensity.png")


def plot_sample_faces(df):
    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    axes = axes.flatten()

    for emotion_id in range(7):
        subset = df[df["emotion"] == emotion_id]

        row = subset.sample(
            n=1,
            random_state=42
        ).iloc[0]

        image = np.fromstring(
            row["pixels"],
            sep=" ",
            dtype=np.uint8
        ).reshape(48, 48)

        axes[emotion_id].imshow(image, cmap="gray")
        axes[emotion_id].set_title(EMOTIONS[emotion_id])
        axes[emotion_id].axis("off")

    axes[7].axis("off")

    fig.suptitle("Sample Images from FER-2013")

    save_plot("04_sample_faces.png")


def plot_mean_intensity_by_emotion(df):
    sample = df.sample(
        n=min(5000, len(df)),
        random_state=42
    )

    mean_values = []

    for _, row in sample.iterrows():
        pixels = np.fromstring(
            row["pixels"],
            sep=" ",
            dtype=np.uint8
        )

        mean_values.append({
            "Emotion": EMOTIONS[int(row["emotion"])],
            "Mean intensity": pixels.mean()
        })

    intensity_df = pd.DataFrame(mean_values)

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=intensity_df,
        x="Emotion",
        y="Mean intensity"
    )

    plt.title("Mean Pixel Intensity by Emotion")
    plt.xticks(rotation=30)

    save_plot("05_mean_intensity_by_emotion.png")


def plot_emotion_usage_heatmap(df):
    table = pd.crosstab(
        df["emotion"].map(EMOTIONS),
        df["Usage"]
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Emotion Distribution Across Dataset Splits")
    plt.xlabel("Dataset Split")
    plt.ylabel("Emotion")

    save_plot("06_emotion_usage_heatmap.png")


def main():
    df = load_data()

    print("\nGenerating EDA visualizations...")

    plot_emotion_distribution(df)
    plot_usage_distribution(df)
    plot_pixel_intensity_distribution(df)
    plot_sample_faces(df)
    plot_mean_intensity_by_emotion(df)
    plot_emotion_usage_heatmap(df)

    print("\nEDA COMPLETED SUCCESSFULLY")
    print("Figures directory:", FIGURES_DIR)


if __name__ == "__main__":
    main()
