from pathlib import Path
from itertools import combinations

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "fer2013.csv"


def main():
    df = pd.read_csv(DATA_PATH)

    print("=" * 65)
    print("FER-2013 DUPLICATE AND DATA LEAKAGE ANALYSIS")
    print("=" * 65)

    # Group identical images by their pixel strings
    grouped = df.groupby("pixels").agg(
        total_records=("pixels", "size"),
        number_of_splits=("Usage", "nunique"),
        splits=("Usage", lambda x: sorted(set(x))),
        number_of_labels=("emotion", "nunique"),
        labels=("emotion", lambda x: sorted(set(x)))
    ).reset_index(drop=True)

    # Images appearing in more than one split
    cross_split = grouped[grouped["number_of_splits"] > 1]

    print("\n1. CROSS-SPLIT DUPLICATES")
    print("Unique images in multiple splits:", len(cross_split))
    print("Total records belonging to these images:",
          cross_split["total_records"].sum())

    # Split pair counts
    print("\n2. OVERLAP BY DATASET SPLIT PAIR")

    pair_counts = {}

    for splits in cross_split["splits"]:
        for pair in combinations(splits, 2):
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    for pair, count in sorted(pair_counts.items()):
        print(f"{pair[0]} <-> {pair[1]}: {count} images")

    # Check conflicting emotion labels
    print("\n3. CONFLICTING EMOTION LABELS")

    conflicts = grouped[grouped["number_of_labels"] > 1]

    print("Images with different emotion labels:",
          len(conflicts))

    if not conflicts.empty:
        print("\nExamples:")
        print(conflicts[["total_records", "splits", "labels"]].head(10))

    # Exact duplicate rows
    print("\n4. EXACT DUPLICATE ROWS")

    print("Duplicate rows:", df.duplicated().sum())

    # Repeated images inside each split
    print("\n5. DUPLICATES WITHIN EACH SPLIT")

    for split_name in df["Usage"].unique():
        subset = df[df["Usage"] == split_name]

        repeated = subset["pixels"].duplicated().sum()

        print(f"{split_name}: {repeated} repeated image records")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
