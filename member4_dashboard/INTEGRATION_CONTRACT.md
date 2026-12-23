# SeniorCare Dashboard Integration Contract

This contract describes the three existing component pipelines. Their inputs and feature definitions are separate and must not be combined. It supports a research dashboard only; it does not establish clinical accuracy, diagnose a condition, or replace emergency services. PAMAP2 participants are not necessarily elderly.

## Member 1 – Heart-rate regression

- **Artifact:** `member1_prediction/seniorcare_gradient_boosting.joblib` (Joblib package; estimator at `model`).
- **Input to estimator:** one row with the package's ordered `feature_columns` list: 60 columns consisting of 30 rolling means followed by 30 rolling standard deviations. The 30 source channels, in order, are for each of hand, chest, ankle: temperature; `acc_16g_x/y/z`; gyroscope x/y/z; magnetometer x/y/z. Use the exact names and order stored in the artifact.
- **Raw-to-feature preprocessing:** order one participant's sensor stream by timestamp. For each timestamp, calculate means and standard deviations over the preceding one second only (`closed="left"`), with at least 50 observations. Exclude the current row from the feature window. The notebook retains rows only when every engineered feature and the current `heart_rate` target is present; it does not impute the target. Participant streams must never be mixed.
- **Minimum data:** at least 50 usable prior observations in the preceding one second and all 60 features finite. This is an observation-count rule, not a fixed raw-window shape.
- **Output:** model `predict` returns an estimated heart rate in BPM. Label it **estimated heart rate**, with model provenance; never present it as a ground-truth reading. The target is a sensor-derived measurement, not activity duration or energy expenditure. Organizer acceptance is unresolved.
- **Invalid input:** withhold an estimate when timestamp order is invalid, the preceding window is too short, a required sensor value is missing/non-finite, or the required feature columns/order do not match. Do not silently impute or substitute another pipeline's features.
- **Limitations:** evaluated on two held-out PAMAP2 participants in the reported split; PAMAP2 is not elderly-specific. Not for diagnosis or clinical decisions.

## Member 2 – Activity classification

- **Artifact:** `member2_classification/models/seniorcare_activity_classifier.joblib`. The notebook package contains an estimator and feature metadata; the notebook defines the helper functions `extract_window_features` and `predict_activity`.
- **Raw input:** exactly one `(256, 18)` window at approximately 100 Hz. Channel order is hand, chest, ankle; for each location, `acc16_x`, `acc16_y`, `acc16_z`, then `gyro_x`, `gyro_y`, `gyro_z`. A DataFrame must provide these channel names; an array must use this exact order.
- **Windowing:** training windows use 256 consecutive readings with a 128-reading step (50% overlap). Each window stays within a continuous participant/activity segment; the notebook begins a new segment at participant or activity changes, nonpositive timestamp differences, or gaps over 0.03 seconds. Activity ID 0 is excluded from training. At inference, supply a complete segment-consistent window.
- **Features:** for each channel in the order above, compute six statistics in statistic-major order: mean, population standard deviation (`numpy.std`), minimum, maximum, median and root mean square. This produces 108 ordered features. No additional scaler is applied by the notebook's Random Forest inference helper.
- **Minimum data:** all 256×18 values must be finite. The notebook raises an error for a wrong shape, missing channel, or non-finite value; the dashboard should show “insufficient or invalid sensor window” and not predict.
- **Output:** the notebook helper returns `activity_id`, `activity_name` and `class_scores`. The scores are Random Forest vote fractions, not calibrated probabilities or ground truth. Present the category as a model prediction.
- **Compatibility status:** the artifact fails to load in the project Python 3.13.5 / scikit-learn 1.10.0 environment. It loaded and passed synthetic and real-window inference smoke tests in system Python 3.13.5 / scikit-learn 1.8.0, but emitted `InconsistentVersionWarning`; the artifact records scikit-learn 1.9.1. The version-matched runtime remains unverified. See `member2_classification/README.md` and `member2_classification/requirements-smoke-tested.txt`; revalidate in the intended runtime before dashboard integration. Do not re-export or retrain the artifact as part of dashboard integration without a separate review.
- **Limitations:** participant-grouped five-fold validation is reported; class performance varies. Dataset participants are not necessarily elderly. This is not a medical classifier.

## Member 3 – Activity-profile clustering

- **Historical outputs:** `member3_clustering/outputs/final_clustered_windows.csv`, `final_cluster_sizes.csv`, and `final_activity_composition.csv` are the recommended dashboard inputs for the primary analysis. They summarize 5,649 saved windows.
- **Sensitivity outputs:** files under `member3_clustering/sensitivity_audit/` compare the original 114-feature run with a 66-feature alternative. They are audit evidence only, not primary dashboard data, and do not replace or relabel the `final_` outputs.
- **Saved row fields:** `final_clustered_windows.csv` contains `subject`, `activityID`, and `cluster`. The other two files contain per-cluster counts and activity composition percentages. These files are historical analysis outputs, not a real-time inference API; the repository does not contain a persisted scaler, PCA transform, or K-Means model for live assignments.
- The final clustered-window CSV does not include timestamps, window start times, window end times, or a chronological window index. It supports historical cluster distribution, activity composition, participant and activity filtering, but cannot independently support chronological activity timelines or duration calculations.
- **Training feature pipeline:** the primary notebook uses 102 means and standard deviations from 51 sensor channels plus 12 acceleration-magnitude features (114 total). For each of hand, chest and ankle, it computes Euclidean magnitude for both the 16g and 6g accelerometer ranges, then mean and standard deviation for each range: four engineered features per sensor location. The notebook applies StandardScaler, PCA with five components, then K-Means with K=4. Primary windows are five seconds and are created within activity segments. The final CSVs do not carry those 114 features.
- **Minimum data / invalid input:** there is no supported live input shape or real-time minimum-window contract in the repository. Do not create cluster IDs from incoming sensor data using the CSVs. If a historical row is incomplete or inconsistent, mark it unavailable and do not infer or relabel it.
- **Output meaning:** cluster IDs are arbitrary group identifiers, not activity-class predictions. Use the saved composition only as a descriptive summary. Keep `activityID` as the dataset label field and `cluster` as the cluster assignment field; never conflate them.
- **Limitations:** the reported silhouette values are internal clustering scores. LOPO cluster purity is descriptive, not classification accuracy. Participant 109 has very few independent windows. Profiles are exploratory and not clinical findings.

## Cross-component display rules

- Preserve each component's own windowing, feature order and preprocessing. Do not feed one component's features or outputs into another model unless a separately reviewed interface explicitly defines that transformation.
- Show predictions as estimates, with the target/category and source component identified. Do not represent predictions as observed ground truth.
- Do not present cluster IDs as activity predictions, and do not imply that any component diagnoses a condition or provides emergency monitoring.
- When a model artifact cannot load or input checks fail, show an unavailable/invalid status rather than fabricated values or silent fallbacks.
