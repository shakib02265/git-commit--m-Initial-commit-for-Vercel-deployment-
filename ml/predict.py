import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd  # ✅ Added for DataFrame conversion

# Path to the trained model
MODEL_PATH = Path(__file__).parent / "model.joblib"


def letter_grade(score):
    """Convert numeric score to a letter grade."""
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def main():
    """Reads JSON input, runs prediction, prints JSON output."""
    raw = sys.stdin.read().strip()
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"Invalid JSON: {e}"}))
        return

    # Validate required fields
    required = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        print(json.dumps({"error": f"Missing fields: {missing}"}))
        return

    # Check model file
    if not MODEL_PATH.exists():
        print(json.dumps({"error": f"Model not found at {MODEL_PATH}. Train the model first."}))
        return

    # Load the model
    model = joblib.load(MODEL_PATH)

    # Ensure numeric values
    try:
        data["reading_score"] = float(data["reading_score"])
        data["writing_score"] = float(data["writing_score"])
    except Exception:
        print(json.dumps({"error": "reading_score and writing_score must be numeric"}))
        return

    # Prepare input as DataFrame (✅ important fix)
    X = pd.DataFrame([{
        "gender": data["gender"],
        "race_ethnicity": data["race_ethnicity"],
        "parental_level_of_education": data["parental_level_of_education"],
        "lunch": data["lunch"],
        "test_preparation_course": data["test_preparation_course"],
        "reading_score": data["reading_score"],
        "writing_score": data["writing_score"],
    }])

    # Run prediction
    pred = model.predict(X)[0]
    pred_clamped = float(np.clip(pred, 0, 100))

    # Prepare output
    result = {
        "predicted_math_score": round(pred_clamped, 2),
        "grade": letter_grade(pred_clamped),
        "passed": pred_clamped >= 60,
        "inputs": data,
    }

    # Print JSON to stdout
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # ✅ Corrected here too
    main()