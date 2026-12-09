
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image

try:
    from .rules import (
        CLASS_NAMES,
        run_pre_rules,
        run_post_processing
    )
except ImportError:
    from rules import (
        CLASS_NAMES,
        run_pre_rules,
        run_post_processing
    )


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "deep_cnn.keras"


class HybridEmotionSystem:

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"CNN model not found: {self.model_path}"
            )

        print("Loading Deep CNN model...")
        self.model = tf.keras.models.load_model(
            self.model_path
        )

        print("Hybrid Emotion System initialized.")

    def prepare_image(self, image):
        """
        Convert input image into FER-2013 format:
        grayscale, 48x48, float32, normalized to [0, 1].
        """

        if isinstance(image, (str, Path)):
            pil_image = Image.open(image)
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            raise TypeError(
                "Input must be a file path or PIL Image."
            )

        pil_image = pil_image.convert("L")
        pil_image = pil_image.resize((48, 48))

        image_array = np.asarray(
            pil_image,
            dtype=np.float32
        )

        # Convert to [0, 1]
        image_array = image_array / 255.0

        # Shape: (48, 48, 1)
        image_array = np.expand_dims(
            image_array,
            axis=-1
        )

        return image_array

    def predict(self, image, filename=None, consent_confirmed=False):

        # Determine filename for format validation
        if filename is None:
            if isinstance(image, (str, Path)):
                filename = Path(image).name
            elif isinstance(image, Image.Image):
                filename = "uploaded_image.png"
            else:
                filename = ""

        # Step 1: Prepare image
        try:
            prepared_image = self.prepare_image(image)

        except Exception as error:
            return {
                "success": False,
                "status": "error",
                "message": f"Image processing failed: {error}",
                "predicted_class": None,
                "confidence": None,
                "fired_rules": []
            }

        # Step 2: Expert pre-rules
        pre_result = run_pre_rules(
            image=prepared_image,
            filename=filename,
            consent_confirmed=consent_confirmed
        )

        if not pre_result["accepted"]:
            return {
                "success": False,
                "status": "blocked",
                "message": "Input was blocked by expert rules.",
                "predicted_class": None,
                "confidence": None,
                "review_required": True,
                "fired_rules": pre_result["fired_rules"]
            }

        # Step 3: CNN prediction
        probabilities = self.model.predict(
            np.expand_dims(prepared_image, axis=0),
            verbose=0
        )[0]

        # Step 4: Expert post-processing
        post_result = run_post_processing(
            probabilities=probabilities,
            class_names=CLASS_NAMES
        )

        all_events = (
            pre_result["fired_rules"]
            + post_result["fired_rules"]
        )

        review_required = (
            pre_result["review_required"]
            or post_result["review_required"]
        )

        # Step 5: Final decision
        if not post_result["valid"]:
            status = "review_required"
            message = "CNN output requires additional review."
        elif review_required:
            status = "review_required"
            message = "Prediction requires additional review."
        else:
            status = "success"
            message = "Facial-expression classification completed."

        return {
            "success": post_result["valid"],
            "status": status,
            "message": message,
            "predicted_class": post_result["predicted_class"],
            "confidence": post_result["confidence"],
            "margin": post_result["margin"],
            "review_required": review_required,
            "probabilities": {
                name: float(probability)
                for name, probability in zip(
                    CLASS_NAMES,
                    probabilities
                )
            },
            "fired_rules": all_events,
            "disclaimer": post_result["disclaimer"]
        }


if __name__ == "__main__":

    system = HybridEmotionSystem()

    print("\nHybrid system loaded successfully.")
    print("Available classes:", CLASS_NAMES)
