from pathlib import Path

import joblib

from .preprocessing import (
    extract_window_features as _extract_window_features
)


# Load the trained model package once when this module is imported
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "seniorcare_activity_classifier.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found: {MODEL_PATH}"
    )

model_package = joblib.load(MODEL_PATH)

loaded_model = model_package["model"]


def extract_window_features(raw_window):
    """
    Extract the 108 features required by the trained model.
    """

    return _extract_window_features(
        raw_window,
        model_package
    )


def predict_activity(raw_window):
    """
    Predict the physical activity from one 256 x 18
    PAMAP2 sensor window.

    Returns:
        activity_id
        activity_name
        class_scores (Random Forest vote fractions)
    """

    # Extract features
    input_features = extract_window_features(raw_window)

    # Predict activity
    prediction = loaded_model.predict(input_features)[0]

    predicted_id = int(prediction)

    activity_name = model_package[
        "activity_mapping"
    ][predicted_id]

    # Obtain Random Forest vote fractions
    scores = loaded_model.predict_proba(input_features)[0]

    class_scores = []

    for class_id, score in zip(
        loaded_model.classes_,
        scores
    ):

        class_scores.append({
            "activity_id": int(class_id),

            "activity_name": model_package[
                "activity_mapping"
            ][int(class_id)],

            "score": round(float(score), 4)
        })

    class_scores = sorted(
        class_scores,
        key=lambda x: x["score"],
        reverse=True
    )

    return {
        "activity_id": predicted_id,
        "activity_name": activity_name,
        "class_scores": class_scores
    }
