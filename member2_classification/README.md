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
- Loaded Protocol recordings from nine participants.
- Removed transient activity ID 0.
- Excluded invalid orientation features.
- Excluded heart rate from the initial classifier.
- Selected 18 accelerometer and gyroscope channels.
- Extracted overlapping time windows.
- Generated 108 statistical features per window.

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
Five-fold participant-grouped cross-validation.

- Accuracy: 83.16%
- Macro Precision: 83.57%
- Macro Recall: 74.67%
- Macro F1: 76.40%
- Weighted F1: 82.97%

## Hyperparameter Tuning
RandomizedSearchCV and nested GroupKFold
were used for hyperparameter tuning.

The tuned model did not outperform the original
Random Forest in overall accuracy or Macro F1.

## Prediction System
The prediction function accepts 256 consecutive
sensor readings from 18 sensor channels.

It extracts 108 statistical features and predicts
one of 12 physical activity categories.

## Model Artifact
models/seniorcare_activity_classifier.joblib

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