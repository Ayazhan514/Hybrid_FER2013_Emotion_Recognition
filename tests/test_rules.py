
import numpy as np
import pytest

from src.rules import (
    CLASS_NAMES,
    run_hard_constraints,
    run_data_validation,
    run_post_processing,
    run_pre_rules
)


# --------------------------------------------------
# TEST 1: Valid image is accepted
# --------------------------------------------------

def test_valid_image_is_accepted():
    image = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)

    result = run_pre_rules(
        image=image,
        filename="test.jpg",
        consent_confirmed=True
    )

    assert result["accepted"] is True


# --------------------------------------------------
# TEST 2: Missing image is blocked
# --------------------------------------------------

def test_missing_image_is_blocked():
    events = run_hard_constraints(
        image=None,
        filename="test.jpg",
        consent_confirmed=True
    )

    assert "H01" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 3: Missing consent is blocked
# --------------------------------------------------

def test_missing_consent_is_blocked():
    image = np.zeros((48, 48), dtype=np.uint8)

    events = run_hard_constraints(
        image=image,
        filename="test.jpg",
        consent_confirmed=False
    )

    assert "H02" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 4: Unsupported extension is blocked
# --------------------------------------------------

def test_unsupported_extension_is_blocked():
    image = np.zeros((48, 48), dtype=np.uint8)

    events = run_hard_constraints(
        image=image,
        filename="test.txt",
        consent_confirmed=True
    )

    assert "H03" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 5: Incorrect image dimensions are blocked
# --------------------------------------------------

def test_incorrect_image_dimensions_are_blocked():
    image = np.zeros((64, 64), dtype=np.uint8)

    events = run_hard_constraints(
        image=image,
        filename="test.jpg",
        consent_confirmed=True
    )

    assert "H04" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 6: Non-numeric image data is rejected
# --------------------------------------------------

def test_non_numeric_image_is_rejected():
    image = np.full((48, 48), "invalid")

    events = run_data_validation(image)

    assert "D01" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 7: NaN values are rejected
# --------------------------------------------------

def test_nan_values_are_rejected():
    image = np.zeros((48, 48), dtype=np.float32)
    image[0, 0] = np.nan

    events = run_data_validation(image)

    assert "D02" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 8: Out-of-range pixel values are rejected
# --------------------------------------------------

def test_out_of_range_pixels_are_rejected():
    image = np.zeros((48, 48), dtype=np.float32)
    image[0, 0] = -1

    events = run_data_validation(image)

    assert "D03" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 9: Low contrast image generates warning
# --------------------------------------------------

def test_low_contrast_generates_warning():
    image = np.full((48, 48), 128, dtype=np.uint8)

    events = run_data_validation(image)

    assert "D04" in [event["rule_id"] for event in events]


# --------------------------------------------------
# TEST 10: Invalid probability count requires review
# --------------------------------------------------

def test_invalid_probability_count_requires_review():
    probabilities = np.array([0.5, 0.5])

    result = run_post_processing(
        probabilities,
        class_names=CLASS_NAMES
    )

    assert result["valid"] is False
    assert result["review_required"] is True
    assert result["fired_rules"][0]["rule_id"] == "P01"


# --------------------------------------------------
# TEST 11: Low confidence requires human review
# --------------------------------------------------

def test_low_confidence_requires_review():
    probabilities = np.array([
        0.40, 0.30, 0.10, 0.08, 0.06, 0.04, 0.02
    ])

    result = run_post_processing(probabilities)

    assert result["valid"] is True
    assert result["review_required"] is True
    assert "P04" in [
        event["rule_id"] for event in result["fired_rules"]
    ]


# --------------------------------------------------
# TEST 12: High confidence prediction is valid
# --------------------------------------------------

def test_high_confidence_prediction():
    probabilities = np.array([
        0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01
    ])

    result = run_post_processing(probabilities)

    assert result["valid"] is True
    assert result["review_required"] is False
    assert result["predicted_class"] == "Angry"


# --------------------------------------------------
# TEST 13: Ethical disclaimer is always included
# --------------------------------------------------

def test_ethical_disclaimer_is_included():
    probabilities = np.array([
        0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01
    ])

    result = run_post_processing(probabilities)

    assert "does not determine" in result["disclaimer"]


# --------------------------------------------------
# TEST 14: Invalid probability sum requires review
# --------------------------------------------------

def test_invalid_probability_sum_requires_review():
    probabilities = np.array([
        0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
    ])

    result = run_post_processing(probabilities)

    assert result["valid"] is False
    assert result["review_required"] is True
    assert result["fired_rules"][0]["rule_id"] == "P03"


# --------------------------------------------------
# TEST 15: Negative probabilities require review
# --------------------------------------------------

def test_negative_probabilities_require_review():
    probabilities = np.array([
        -0.1, 0.3, 0.2, 0.2, 0.2, 0.1, 0.1
    ])

    result = run_post_processing(probabilities)

    assert result["valid"] is False
    assert result["review_required"] is True
    assert result["fired_rules"][0]["rule_id"] == "P02"
