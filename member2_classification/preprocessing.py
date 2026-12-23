import numpy as np
import pandas as pd


def extract_window_features(raw_window, model_package):
    """
    Convert one raw PAMAP2 sensor window into the
    108 statistical features expected by the classifier.

    Expected input:
        DataFrame or NumPy array with shape (256, 18)

    Returns:
        DataFrame with shape (1, 108)
    """

    expected_features = model_package["sensor_features"]

    # Accept a DataFrame or NumPy array
    if isinstance(raw_window, pd.DataFrame):

        missing_columns = [
            col for col in expected_features
            if col not in raw_window.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing sensor columns: {missing_columns}"
            )

        values = raw_window[expected_features].to_numpy(
            dtype=np.float32
        )

    else:
        values = np.asarray(raw_window, dtype=np.float32)

    # Validate window dimensions
    expected_shape = (
        model_package["window_size"],
        len(expected_features)
    )

    if values.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"but received {values.shape}"
        )

    # Reject missing or infinite values
    if not np.isfinite(values).all():
        raise ValueError(
            "Sensor window contains missing or invalid values."
        )

    # Extract features in the exact training order
    features = []

    for statistic in model_package["feature_statistics"]:

        if statistic == "mean":
            result = np.mean(values, axis=0)

        elif statistic == "std":
            result = np.std(values, axis=0)

        elif statistic == "min":
            result = np.min(values, axis=0)

        elif statistic == "max":
            result = np.max(values, axis=0)

        elif statistic == "median":
            result = np.median(values, axis=0)

        elif statistic == "rms":
            result = np.sqrt(np.mean(values ** 2, axis=0))

        else:
            raise ValueError(
                f"Unsupported feature statistic: {statistic}"
            )

        features.append(result)

    feature_vector = np.concatenate(features)

    feature_names = model_package["feature_names"]

    if len(feature_vector) != len(feature_names):
        raise ValueError(
            "Extracted feature count does not match the model."
        )

    return pd.DataFrame(
        [feature_vector],
        columns=feature_names
    )
