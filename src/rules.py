
from pathlib import Path
import numpy as np


CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CONFIDENCE_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.10


def make_event(rule_id, group, condition, action, message, source):
    """Create a structured record about a fired expert rule."""
    return {
        "rule_id": rule_id,
        "group": group,
        "condition": condition,
        "action": action,
        "message": message,
        "source": source
    }


# ============================================================
# GROUP 1: HARD CONSTRAINTS (H01-H05)
# These rules block invalid or unauthorized input.
# ============================================================

def run_hard_constraints(image, filename="", consent_confirmed=False):
    events = []

    # H01: Image must be provided.
    if image is None:
        events.append(make_event(
            "H01",
            "Hard Constraint",
            "Image is missing",
            "BLOCK",
            "No image was provided.",
            "Project input requirements"
        ))

    # H02: User must confirm authorization/consent.
    if not consent_confirmed:
        events.append(make_event(
            "H02",
            "Hard Constraint",
            "Consent was not confirmed",
            "BLOCK",
            "Image processing requires confirmation of permission to use the image.",
            "Project ethical requirements"
        ))

    # H03: Only supported image file formats are accepted.
    if filename:
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            events.append(make_event(
                "H03",
                "Hard Constraint",
                f"Unsupported extension: {extension}",
                "BLOCK",
                "Use JPG, JPEG, PNG, BMP or WEBP image format.",
                "Project technical requirements"
            ))

    # H04: Image must have the expected spatial dimensions.
    if image is not None:
        array = np.asarray(image)

        if array.ndim not in (2, 3) or array.shape[:2] != (48, 48):
            events.append(make_event(
                "H04",
                "Hard Constraint",
                f"Received image shape: {array.shape}",
                "BLOCK",
                "The model requires an image with dimensions 48x48.",
                "FER-2013 dataset specification"
            ))

    # H05: Only grayscale or RGB images are accepted.
    if image is not None:
        array = np.asarray(image)

        if array.ndim == 3 and array.shape[2] not in (1, 3):
            events.append(make_event(
                "H05",
                "Hard Constraint",
                f"Unsupported channel count: {array.shape[2]}",
                "BLOCK",
                "Only grayscale and RGB images are supported.",
                "Project preprocessing requirements"
            ))

    return events


# ============================================================
# GROUP 2: DATA VALIDATION (D01-D05)
# These rules check numerical validity and basic image quality.
# ============================================================

def run_data_validation(image):
    events = []

    if image is None:
        return events

    array = np.asarray(image)

    # D01: Pixel values must be numeric.
    if not np.issubdtype(array.dtype, np.number):
        events.append(make_event(
            "D01",
            "Data Validation",
            f"Non-numeric image dtype: {array.dtype}",
            "BLOCK",
            "Image pixel values must be numeric.",
            "Project preprocessing requirements"
        ))
        return events

    # D02: Pixel values must not contain NaN or infinity.
    if not np.all(np.isfinite(array)):
        events.append(make_event(
            "D02",
            "Data Validation",
            "Image contains NaN or infinite values",
            "BLOCK",
            "Image contains invalid numerical values.",
            "Project data validation requirements"
        ))
        return events

    # Convert values to float for range and quality checks.
    values = array.astype(np.float32)

    # D03: Pixel values must be in [0, 255] or [0, 1].
    min_value = float(np.min(values))
    max_value = float(np.max(values))

    valid_range = (
        min_value >= 0
        and max_value <= 255
    )

    if not valid_range:
        events.append(make_event(
            "D03",
            "Data Validation",
            f"Pixel range is [{min_value}, {max_value}]",
            "BLOCK",
            "Pixel values must be within the range 0-255.",
            "FER-2013 dataset specification"
        ))
        return events

    # Convert normalized images to the 0-255 scale.
    if max_value <= 1.0:
        values = values * 255.0

    # D04: Very low contrast is a quality warning.
    if float(np.std(values)) < 5.0:
        events.append(make_event(
            "D04",
            "Data Validation",
            "Image standard deviation is below 5",
            "WARN",
            "Image has very low contrast. Prediction may be unreliable.",
            "Project image quality requirements"
        ))

    # D05: Extremely dark or bright images are warnings.
    mean_intensity = float(np.mean(values))

    if mean_intensity <= 5.0 or mean_intensity >= 250.0:
        events.append(make_event(
            "D05",
            "Data Validation",
            f"Mean pixel intensity is {mean_intensity:.2f}",
            "WARN",
            "Image is extremely dark or bright. Check lighting conditions.",
            "Project image quality requirements"
        ))

    return events


# ============================================================
# GROUP 3: POST-PROCESSING (P01-P05)
# These rules check CNN probabilities and limit interpretation.
# ============================================================

def run_post_processing(
    probabilities,
    class_names=None,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    margin_threshold=MARGIN_THRESHOLD
):
    if class_names is None:
        class_names = CLASS_NAMES

    events = []
    probs = np.asarray(probabilities, dtype=np.float64)

    # P01: The output must contain exactly seven class probabilities.
    if probs.ndim != 1 or len(probs) != len(class_names):
        events.append(make_event(
            "P01",
            "Post-processing",
            f"Expected {len(class_names)} probabilities",
            "REVIEW",
            "CNN output has an invalid number of classes.",
            "Project CNN output requirements"
        ))

        return {
            "valid": False,
            "review_required": True,
            "predicted_class": None,
            "confidence": None,
            "margin": None,
            "fired_rules": events,
            "disclaimer": (
                "The system classifies visible facial-expression patterns "
                "and does not determine a person's actual emotional state "
                "or attention."
            )
        }

    # P02: Probabilities must be finite and non-negative.
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        events.append(make_event(
            "P02",
            "Post-processing",
            "Invalid probability values",
            "REVIEW",
            "CNN output contains invalid probability values.",
            "Project CNN output requirements"
        ))

        return {
            "valid": False,
            "review_required": True,
            "predicted_class": None,
            "confidence": None,
            "margin": None,
            "fired_rules": events,
            "disclaimer": (
                "The system classifies visible facial-expression patterns "
                "and does not determine a person's actual emotional state "
                "or attention."
            )
        }

    # P03: Softmax probabilities should sum approximately to 1.
    probability_sum = float(np.sum(probs))

    if not np.isclose(probability_sum, 1.0, atol=0.01):
        events.append(make_event(
            "P03",
            "Post-processing",
            f"Probability sum is {probability_sum:.4f}",
            "REVIEW",
            "CNN probabilities do not sum approximately to 1.",
            "Project CNN output requirements"
        ))

        return {
            "valid": False,
            "review_required": True,
            "predicted_class": None,
            "confidence": None,
            "margin": None,
            "fired_rules": events,
            "disclaimer": (
                "The system classifies visible facial-expression patterns "
                "and does not determine a person's actual emotional state "
                "or attention."
            )
        }

    # Calculate predicted class, confidence and top-two margin.
    sorted_probs = np.sort(probs)

    predicted_index = int(np.argmax(probs))
    confidence = float(probs[predicted_index])
    margin = float(sorted_probs[-1] - sorted_probs[-2])

    review_required = False

    # P04: Low confidence or a small top-two margin requires review.
    if (
        confidence < confidence_threshold
        or margin < margin_threshold
    ):
        review_required = True

        events.append(make_event(
            "P04",
            "Post-processing",
            (
                f"Confidence={confidence:.4f}, "
                f"margin={margin:.4f}"
            ),
            "REVIEW",
            "Prediction is uncertain. Additional human review is required.",
            "Project decision policy"
        ))

    # P05: The model must not claim to determine actual emotions or attention.
    events.append(make_event(
        "P05",
        "Post-processing",
        "Every prediction is limited to visible facial-expression classification",
        "LIMIT_INTERPRETATION",
        "Do not interpret the predicted class as actual emotion or attention.",
        "Project ethical requirements"
    ))

    return {
        "valid": True,
        "review_required": review_required,
        "predicted_class": class_names[predicted_index],
        "confidence": confidence,
        "margin": margin,
        "fired_rules": events,
        "disclaimer": (
            "The system classifies visible facial-expression patterns "
            "and does not determine a person's actual emotional state "
            "or attention."
        )
    }


# ============================================================
# MAIN PRE-PROCESSING RULE PIPELINE
# ============================================================

def run_pre_rules(image, filename="", consent_confirmed=False):
    hard_events = run_hard_constraints(
        image=image,
        filename=filename,
        consent_confirmed=consent_confirmed
    )

    data_events = run_data_validation(image)

    all_events = hard_events + data_events

    blocked = any(
        event["action"] == "BLOCK"
        for event in all_events
    )

    warnings = [
        event for event in all_events
        if event["action"] == "WARN"
    ]

    return {
        "accepted": not blocked,
        "review_required": bool(warnings),
        "fired_rules": all_events
    }


if __name__ == "__main__":
    print("EXPERT RULES MODULE")
    print("Total rules: 15")
    print("Hard Constraints: H01-H05")
    print("Data Validation: D01-D05")
    print("Post-processing: P01-P05")
