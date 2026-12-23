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

Total: 18 × 6 = 108 features.

The feature order and sensor channel order are stored in the
model package.

## Prediction usage

Run from the repository root:

    import pandas as pd

    from member2_classification.prediction import predict_activity

    window = pd.read_csv(
        "member2_classification/test_examples/real_sensor_window.csv"
    )

    result = predict_activity(window)
    print(result)

The input must contain 256 readings and all 18 required sensor
channels. NumPy inputs must follow the exact training channel order.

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
