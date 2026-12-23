"""SeniorCare Member 2: Activity Classification."""

from .prediction import (
    predict_activity,
    extract_window_features
)

__all__ = [
    "predict_activity",
    "extract_window_features"
]
