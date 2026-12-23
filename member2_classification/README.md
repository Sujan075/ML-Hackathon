# SeniorCare — Member 2: Activity Classification

## Overview
This module classifies physical activities using PAMAP2 sensor
readings and a trained Random Forest classifier.

## Model specifications
- Model: Random Forest Classifier
- Input: 256 consecutive sensor readings
- Sensor channels: 18
- Sampling frequency: 100 Hz
- Window duration: 2.56 seconds
- Extracted features: 108
- Activity classes: 12

## Project files
- models/seniorcare_activity_classifier.joblib
- preprocessing.py
- prediction.py
- requirements.txt
- test_member2.py
- test_examples/real_sensor_window.csv
- test_examples/real_sensor_test_metadata.json
- reports/
- activity_classification.ipynb

## Tested environment
- Python 3.12.5
- NumPy 2.3.5
- Pandas 2.3.3
- Scikit-learn 1.9.1
- Joblib 1.6.0
- Matplotlib 3.10.0

Install dependencies from the repository root:

    python -m pip install -r member2_classification/requirements.txt

Use a compatible scikit-learn version when loading the saved model.

## Feature extraction
Each of the 18 sensor channels has six statistical features:
1. Mean
2. Standard deviation
3. Minimum
4. Maximum
5. Median
6. Root Mean Square (RMS)
## Preprocessing
- Dataset: PAMAP2 Protocol recordings from nine participants.
- Removed transient activity ID 0.
- Excluded invalid orientation features.
- Excluded heart rate from the initial classifier.
- Selected 18 accelerometer and gyroscope channels.
- Extracted overlapping time windows.
- Generated 108 statistical features per window.

The 12 activity classes are Lying, Sitting, Standing, Walking, Running, Cycling, Nordic Walking, Ascending Stairs, Descending Stairs, Vacuum Cleaning, Ironing and Rope Jumping. Transient activity ID 0 is excluded.

## Window Configuration
- Sampling frequency: 100 Hz
- Window size: 256 readings
- Window duration: 2.56 seconds
- Step size: 128 readings
- Overlap: 50%

Total: 18 × 6 = 108 features.

The feature order and sensor channel order are stored in the
model package.

## Prediction usage

Run from the repository root:

    import pandas as pd

    from member2_classification.prediction import predict_activity
## Model Comparison

These are pooled out-of-fold results from `model_comparison.csv`:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Original Random Forest | 83.16% | 76.40% |
| Tuned Random Forest (nested CV) | 82.86% | 76.22% |

## Hyperparameter Tuning
RandomizedSearchCV with participant-grouped folds and nested GroupKFold were used for hyperparameter tuning. The nested values in the comparison table are pooled across out-of-fold predictions. In `nested_cv_results.csv`, the arithmetic means of the five fold metrics are Accuracy 82.63% and Macro F1 78.42%. These differ because macro F1 is nonlinear and fold sizes differ.

    window = pd.read_csv(
        "member2_classification/test_examples/real_sensor_window.csv"
    )

    result = predict_activity(window)
    print(result)

The input must contain 256 readings and all 18 required sensor
channels. NumPy inputs must follow the exact training channel order.
## Prediction System

The notebook's `predict_activity` helper accepts one 256-reading window at approximately 100 Hz, with 18 channels in this order: for `hand`, `chest`, then `ankle`, the x/y/z `acc16` channels followed by the x/y/z gyroscope channels. A DataFrame must use those names; an array must have shape `(256, 18)` in that same order. The window must be finite and contain no missing values.

The helper extracts six statistics per channel in this order: mean, population standard deviation, minimum, maximum, median and root mean square. The resulting 108 features are ordered statistic-major, then channel order above. Windows used in training are 256 readings with a 128-reading step, are kept within a continuous participant/activity segment, and are skipped if any selected sensor value is non-finite. Activity ID 0 is excluded. The notebook helper returns an activity ID, activity name and per-class Random Forest vote fractions; these scores are model outputs, not calibrated probabilities or ground truth.

## Prediction response
The prediction function returns:
- activity_id
- activity_name
- class_scores

The class scores represent Random Forest vote fractions.
They are not calibrated probabilities.

## Evaluation reports
The reports directory contains:
- baseline_classification_report.csv
- baseline_confusion_matrix.png
- normalized_confusion_matrix.png
- classwise_metrics.csv
- actual_vs_predicted_activities.csv
- confusion_matrix.csv
- algorithm_comparison.csv
- model_comparison.csv
- nested_cv_classification_report.csv
- nested_cv_confusion_matrix.png
- nested_cv_results.csv

These cover classification metrics, confusion matrices,
class-wise performance, algorithm comparison and baseline
versus tuned model evaluation.

## Automated testing

Run from the repository root:

    python -m unittest member2_classification.test_member2 -v

The automated tests validate real sensor input, feature extraction,
predictions, NumPy input, missing columns, incorrect window sizes
and invalid sensor values.

## FastAPI integration

Import the shared prediction function:

    from member2_classification.prediction import predict_activity

Pass the incoming 256 × 18 sensor window:

    result = predict_activity(sensor_window)

The returned dictionary can be sent directly as the API response.

Run the backend using an environment compatible with the saved
model's scikit-learn version.

Member 4 should use this shared prediction function rather than
duplicating the model or preprocessing logic.

## Dataset attribution
This work uses the PAMAP2 Physical Activity Monitoring dataset.
Retain its original attribution and usage terms when redistributing
derived data.
The notebook saves a package containing the estimator, feature names, sensor feature order, statistic order, activity mapping, classes, window settings and validation metrics. The package is not a ready-made standalone prediction function; the notebook defines the extraction and prediction helpers.

### Dependency compatibility status

The artifact reports scikit-learn **1.9.1** serialization metadata. It fails to load in the project `.venv` (Python 3.13.5 / scikit-learn 1.10.0) with `TypeError: __cinit__() takes exactly 4 positional arguments (3 given)`. System Python 3.13.5 with scikit-learn 1.8.0, Joblib 1.5.3, NumPy 2.3.5, SciPy 1.16.3 and pandas 2.3.3 loaded the package and passed notebook-helper inference smoke tests on both a synthetic finite window and a real PAMAP2 window. That runtime emits `InconsistentVersionWarning` because it differs from the artifact's recorded scikit-learn version; the test does not establish that 1.8.0 is the training-compatible version or remove the warning. Exact scikit-learn 1.9.1 could not be tested because package-index access failed and no matching wheel was found in the local pip wheel cache.

The tested package pins are recorded in `requirements-smoke-tested.txt`. Use them only as a reproducible smoke-tested runtime; preserve the version-mismatch warning and validate again in the intended deployment environment.

## Reports
The reports directory contains:
- Baseline classification report
- Model comparison
- Nested CV results
- Nested CV classification report
- Baseline confusion matrix
- Nested CV confusion matrix

## Limitations
PAMAP2 is not an elderly-specific dataset.
The model is a research prototype and has not
been clinically validated for elderly monitoring.
