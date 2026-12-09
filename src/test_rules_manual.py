
import numpy as np

from src.rules import run_pre_rules, run_post_processing


print("=" * 55)
print("EXPERT RULES TESTING")
print("=" * 55)

# Test 1: Valid image with confirmed permission
valid_image = np.random.randint(
    20, 230, (48, 48, 1), dtype=np.uint8
)

result = run_pre_rules(
    image=valid_image,
    filename="test.png",
    consent_confirmed=True
)

print("\nTEST 1: Valid image")
print("Accepted:", result["accepted"])
print("Fired rules:", [
    event["rule_id"] for event in result["fired_rules"]
])

# Test 2: Missing image
result = run_pre_rules(
    image=None,
    filename="",
    consent_confirmed=True
)

print("\nTEST 2: Missing image")
print("Accepted:", result["accepted"])
print("Fired rules:", [
    event["rule_id"] for event in result["fired_rules"]
])

# Test 3: Consent not confirmed
result = run_pre_rules(
    image=valid_image,
    filename="test.png",
    consent_confirmed=False
)

print("\nTEST 3: Consent not confirmed")
print("Accepted:", result["accepted"])
print("Fired rules:", [
    event["rule_id"] for event in result["fired_rules"]
])

# Test 4: Unsupported file extension
result = run_pre_rules(
    image=valid_image,
    filename="test.pdf",
    consent_confirmed=True
)

print("\nTEST 4: Unsupported extension")
print("Accepted:", result["accepted"])
print("Fired rules:", [
    event["rule_id"] for event in result["fired_rules"]
])

# Test 5: Low-confidence prediction
probabilities = np.array([
    0.15, 0.10, 0.12, 0.18, 0.16, 0.14, 0.15
])

result = run_post_processing(probabilities)

print("\nTEST 5: Low confidence")
print("Predicted class:", result["predicted_class"])
print("Confidence:", result["confidence"])
print("Review required:", result["review_required"])
print("Fired rules:", [
    event["rule_id"] for event in result["fired_rules"]
])

print("\nEXPERT RULES TESTING COMPLETED")
