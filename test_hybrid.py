
from pathlib import Path

from PIL import Image
from src.decision import HybridEmotionSystem


ROOT_DIR = Path(__file__).resolve().parent

TEST_IMAGE = (
    ROOT_DIR
    / "reports"
    / "worst_errors"
    / "error_1.png"
)


def main():

    print("=" * 55)
    print("HYBRID SYSTEM TEST")
    print("=" * 55)

    if not TEST_IMAGE.exists():
        raise FileNotFoundError(TEST_IMAGE)

    system = HybridEmotionSystem()

    image = Image.open(TEST_IMAGE)

    result = system.predict(
        image=image,
        filename="error_1.png",
        consent_confirmed=True
    )

    print("\nFINAL RESULT")
    print("-" * 40)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nHYBRID TEST COMPLETED")


if __name__ == "__main__":
    main()
