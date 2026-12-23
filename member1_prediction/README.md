# Member 1 – Activity Measurement Prediction (Regression)

## 1. Objective

The objective is to predict a continuous sensor-related measurement from wearable-sensor data in the PAMAP2 Physical Activity Monitoring dataset.

For this implementation, **heart rate (beats per minute, BPM)** is used as the regression target. The model uses recent sensor measurements from the hand, chest and ankle to estimate the current heart-rate observation.

> **Target clarification:** The SeniorCare project brief gives activity duration and energy expenditure as examples of continuous targets. This implementation uses heart rate as an alternative continuous, sensor-recorded target. Confirm that this target interpretation is accepted by the project coordinator. The PAMAP2 participants should not be described as an elderly population, and the model is not a medical diagnostic system.

## 2. Dataset

- Dataset: PAMAP2 Physical Activity Monitoring
- Dataset portion: Protocol
- Participants: Subjects 101–109 (9 participants)
- Original raw records: 2,872,533
- Raw columns: 54, plus one participant identifier after combining the files
- Sensor sampling frequency: approximately 100 Hz
- Sensor locations: Hand, Chest and Ankle
- Regression target: `heart_rate` (BPM)

Heart-rate observations are substantially sparser than the IMU measurements. Missing target values were **not imputed**; rows without an observed heart-rate target were excluded from regression modelling.

## 3. Preprocessing and Feature Engineering

1. Loaded and combined the nine Protocol subject files.
2. Inspected data types, activity distributions, participant counts and missing values.
3. Corrected the accelerometer channel naming to distinguish the ±16g and ±6g measurements according to the PAMAP2 column order.
4. Excluded orientation channels and the ±6g accelerometer channels from the regression feature set. The selected sensor measurements comprise temperature, ±16g acceleration, gyroscope and magnetometer channels for each of the three sensor locations.
5. Selected 30 sensor channels in total (10 per sensor location).
6. Sorted each participant's data by timestamp and calculated rolling features from the **preceding one-second window**. The current timestamp was excluded from the rolling window (`closed="left"`) to avoid using the current sensor row as an input to its target.
7. Required at least 50 observations in the preceding window and calculated the mean and standard deviation for each selected sensor channel.
8. This produced 60 model features: 30 rolling means and 30 rolling standard deviations.
9. Retained rows with a valid current heart-rate target and valid rolling-window features. Target values were not imputed.

The resulting window-level regression dataset contains **262,179 rows** and 60 model features, in addition to target and metadata columns.

## 4. Train/Test Split

A participant-grouped split was used so that no participant appears in both the training and test sets.

| Split | Rows | Participants |
|---|---:|---|
| Training | 184,233 | 101, 103, 104, 105, 106, 107, 109 |
| Testing | 77,946 | 102, 108 |

- Split method: `GroupShuffleSplit`
- Test fraction: 22%
- Random state: 42
- Group column: participant identifier

This split evaluates performance on two participants not represented in model training. Consecutive one-second rolling windows overlap heavily, so rows are not statistically independent; participant grouping is important for reducing participant leakage.

## 5. Regression Methodology

The following regression approaches were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- Polynomial Regression (feature selection, degree-2 polynomial features and Ridge)
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

A Dummy Regressor was also used as a baseline.

MAE, MSE, RMSE and R² were used for evaluation. Scaling was applied within pipelines for the linear and regularized models. Tree-based models were trained without feature scaling.

## 6. Initial Model Comparison

The following results are from the exploratory participant-held-out test split and the initial model configurations.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 18.2834 | 633.5488 | 25.1704 | 0.1173 |
| Ridge | 18.2833 | 633.5406 | 25.1702 | 0.1173 |
| Lasso | 17.9190 | 618.4364 | 24.8684 | 0.1383 |
| ElasticNet | 17.3632 | 589.4941 | 24.2795 | 0.1787 |
| Polynomial Regression | 18.5370 | 755.1203 | 27.4795 | -0.0521 |
| Decision Tree | 18.1487 | 654.6626 | 25.5864 | 0.0879 |
| Random Forest | 17.1369 | 553.0076 | 23.5161 | 0.2295 |
| Gradient Boosting (initial) | 16.5842 | 519.9468 | 22.8023 | 0.2756 |

The initial Gradient Boosting model had the lowest RMSE among these initial model configurations. The tuned model was selected subsequently using grouped cross-validation, rather than selecting hyperparameters from the test-set scores.

## 7. Grouped Cross-Validation and Hyperparameter Tuning

### Five-fold GroupKFold baseline

The original Gradient Boosting configuration was evaluated with five-fold `GroupKFold` on the training participants. Each fold held out one or more entire participants.

- Mean fold RMSE: **21.3451**
- Mean fold R²: **0.1581**
- Combined out-of-fold RMSE: **21.6596**
- Combined out-of-fold MAE: **17.3857**
- Combined out-of-fold R²: **0.2706**

Fold performance varied across participants, indicating that generalisation differs between individuals.

### Gradient Boosting hyperparameter search

A smaller three-fold `GroupKFold` search compared tree depths 2 and 3 while holding the remaining parameters fixed.

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 100 |
| `learning_rate` | 0.05 |
| `max_depth` | **2** |
| `min_samples_split` | 40 |
| `min_samples_leaf` | 20 |
| `subsample` | 0.8 |
| `random_state` | 42 |

- Best three-fold grouped CV RMSE: **21.3695**
- Selected configuration: `max_depth=2`

The three-fold tuning score and the earlier five-fold baseline score use different fold arrangements and should not be interpreted as a direct before/after comparison.

## 8. Final Tuned Model Results

The cross-validation-selected model is the tuned Gradient Boosting Regressor (`max_depth=2`). `GridSearchCV` refitted the best estimator on the complete training split.

| Metric | Training | Test |
|---|---:|---:|
| MAE | 11.2065 | **16.2190** |
| MSE | 216.7341 | **528.7300** |
| RMSE | 14.7219 | **22.9941** |
| R² | 0.6630 | **0.2633** |

The tuned model has a lower test MAE than the initial Gradient Boosting configuration, but slightly higher test MSE and RMSE and slightly lower R². It was retained as the cross-validation-selected configuration; the initial model's marginally better test RMSE does not override the grouped-CV selection process.

## 9. Error Analysis and Diagnostics

### Participant-wise test performance

| Participant | Test rows | Mean residual (actual − predicted) | MAE | RMSE |
|---|---:|---:|---:|---:|
| Subject 102 | 40,784 | 2.120 | 11.704 | 16.337 |
| Subject 108 | 37,162 | 10.788 | 21.174 | 28.567 |

The model performed better on subject 102 than subject 108. Positive mean residuals indicate an average tendency to underpredict heart rate, particularly for subject 108.

### Activity-wise test performance

| Activity ID | Activity | Rows | MAE | RMSE |
|---:|---|---:|---:|---:|
| 0 | Other / Transient | 30,027 | 20.613 | 28.044 |
| 1 | Lying | 4,352 | 11.456 | 13.619 |
| 2 | Sitting | 4,138 | 15.403 | 16.884 |
| 3 | Standing | 4,632 | 6.604 | 8.604 |
| 4 | Walking | 5,843 | 7.222 | 8.530 |
| 5 | Running | 2,269 | 31.442 | 38.718 |
| 6 | Cycling | 4,624 | 11.056 | 14.098 |
| 7 | Nordic Walking | 5,360 | 8.976 | 10.592 |
| 12 | Ascending Stairs | 2,652 | 21.527 | 26.961 |
| 13 | Descending Stairs | 2,274 | 26.187 | 32.282 |
| 16 | Vacuum Cleaning | 4,112 | 6.460 | 8.317 |
| 17 | Ironing | 5,645 | 12.123 | 13.566 |
| 24 | Rope Jumping | 2,018 | 37.991 | 46.156 |

Lower errors were observed for vacuum cleaning, standing and walking. Higher errors were observed for rope jumping, running and stair-related activities. These are descriptive results for the held-out participants, not evidence that activity type causes prediction error.

### Residual diagnostics

Residual-versus-predicted plots showed structure and a wide spread rather than a purely random cloud. The residual histogram was positively skewed, and the Q-Q plot showed substantial tail deviations from normality. Earlier training-set diagnostics also indicated heteroscedasticity. The overlapping rolling windows and continuous sensor recordings create temporal dependence between adjacent observations.

Gradient Boosting does not require normally distributed residuals in order to generate predictions. These diagnostic findings are reported as limitations of the error behaviour and data structure, rather than as a claim that the model is invalid.

## 10. Saved Model and Notebook

The trained model package is saved using Joblib:

- Model: `member1_prediction/seniorcare_gradient_boosting.joblib`
- Notebook: `notebooks/Member1_Activity_Prediction.ipynb`

The saved package contains:

- The fitted Gradient Boosting model
- The ordered list of 60 required feature columns
- Target name (`heart_rate`)
- Selected hyperparameters
- Best grouped-CV RMSE
- Recorded test metrics
- A description of the one-second rolling feature window

The saved estimator expects the **60 engineered rolling-window features**, in the saved feature-column order. It does not accept raw PAMAP2 rows directly. Any dashboard or deployment integration must reproduce the same timestamp ordering, preceding-one-second window construction and feature order before calling `predict`.

## 11. Limitations

- Heart rate is used as an alternative continuous target; it is not activity duration or energy expenditure. Acceptance of this target should be confirmed against the project brief.
- PAMAP2 is a physical-activity dataset and its participants should not be assumed to represent an elderly population.
- Heart-rate readings are sparse compared with the IMU sampling rate; missing target values were excluded rather than imputed.
- Only two participants (102 and 108) form the held-out test split, so the test result should be interpreted cautiously.
- The same held-out participants were inspected during multiple exploratory model comparisons. Therefore, the test results are not a completely untouched final benchmark.
- Grouped cross-validation shows variability between held-out participants.
- Errors are higher for some vigorous and transitional activities, particularly running and rope jumping.
- One-second rolling windows overlap heavily, creating temporal dependence between consecutive observations.
- Residual diagnostics show non-constant error spread and departures from normality.
- The model is intended for exploratory activity-related sensor analysis and must not be used for medical diagnosis or clinical decision-making.

## 12. Conclusion

Eight regression approaches were compared for estimating heart rate from wearable sensor measurements. A one-second preceding-window feature extraction process generated 60 statistical features from 30 selected sensor channels. Participant-aware splitting and grouped cross-validation were used to reduce participant leakage during evaluation and model selection.

The tuned Gradient Boosting Regressor with `max_depth=2` was selected through three-fold GroupKFold hyperparameter search, achieving a grouped-CV RMSE of 21.3695. On the exploratory held-out participant split, it achieved MAE 16.2190, RMSE 22.9941 and R² 0.2633. The results demonstrate predictive signal in the wearable sensor features, while also showing that performance varies substantially across participants and activities. Further validation on additional unseen participants and confirmation of the heart-rate target against the project brief are recommended.
