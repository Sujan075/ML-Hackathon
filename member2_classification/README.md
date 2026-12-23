# Member 2 - Activity Classification

## Project
SeniorCare - Elderly Care and Activity Monitoring
using Machine Learning.

## Objective
Classify physical activities using wearable sensor
measurements from the PAMAP2 dataset.

## Dataset
PAMAP2 Physical Activity Monitoring Dataset.

Source:
https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring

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

## Algorithms
1. Decision Tree
2. Random Forest
3. Linear SVM

## Selected Model
Original Random Forest Classifier.

Parameters:
- n_estimators = 100
- class_weight = balanced_subsample
- min_samples_leaf = 2
- max_features = sqrt
- random_state = 42

## Model Evaluation

Five-fold `GroupKFold` validation groups by participant, so a participant's windows are held out together in each fold. The original Random Forest metrics below are calculated from the combined out-of-fold predictions across all five folds (8,460 windows), not by averaging the five fold scores.

- Accuracy: 83.16%
- Macro Precision: 83.57%
- Macro Recall: 74.67%
- Macro F1: 76.40%
- Weighted F1: 82.97%

## Model Comparison

These are pooled out-of-fold results from `model_comparison.csv`:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Original Random Forest | 83.16% | 76.40% |
| Tuned Random Forest (nested CV) | 82.86% | 76.22% |

## Hyperparameter Tuning
RandomizedSearchCV with participant-grouped folds and nested GroupKFold were used for hyperparameter tuning. The nested values in the comparison table are pooled across out-of-fold predictions. In `nested_cv_results.csv`, the arithmetic means of the five fold metrics are Accuracy 82.63% and Macro F1 78.42%. These differ because macro F1 is nonlinear and fold sizes differ.

The tuned model did not outperform the original
Random Forest in overall accuracy or Macro F1.

## Prediction System

The notebook's `predict_activity` helper accepts one 256-reading window at approximately 100 Hz, with 18 channels in this order: for `hand`, `chest`, then `ankle`, the x/y/z `acc16` channels followed by the x/y/z gyroscope channels. A DataFrame must use those names; an array must have shape `(256, 18)` in that same order. The window must be finite and contain no missing values.

The helper extracts six statistics per channel in this order: mean, population standard deviation, minimum, maximum, median and root mean square. The resulting 108 features are ordered statistic-major, then channel order above. Windows used in training are 256 readings with a 128-reading step, are kept within a continuous participant/activity segment, and are skipped if any selected sensor value is non-finite. Activity ID 0 is excluded. The notebook helper returns an activity ID, activity name and per-class Random Forest vote fractions; these scores are model outputs, not calibrated probabilities or ground truth.

## Model Artifact
models/seniorcare_activity_classifier.joblib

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
