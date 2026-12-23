# Member 1 Regression Integration Handover

Files:
- `Member1_Regression_Integration_Handover.ipynb`: executable handover notebook with the exact schema, preprocessing, `predict_heart_rate()`, real Protocol smoke test, evaluation tables and plot-generation cells.
- `requirements-integration.txt`: integration dependencies, including the known Member 1 runtime versions.

The notebook expects to be run from within a clone of `ML-Hackathon` and loads the existing model at `member1_prediction/seniorcare_gradient_boosting.joblib`. The PAMAP2 Protocol data must be downloaded separately and placed at `datasets/PAMAP2/PAMAP2_Dataset/Protocol/`.

The `.joblib` is still required: it contains the fitted estimator. The notebook contains the executable preprocessing and integration code; it is not a replacement for the model artifact.

The Member 1 artifact was previously smoke-tested in Python 3.13.5 / scikit-learn 1.10.0 / Joblib 1.6.0. The notebook re-runs feature-parity and test-split reproduction checks in the recipient's local environment. Do not describe the reproduced plots as validated until those cells have run against actual Protocol recordings.
