# Member 3 – Activity Profile Clustering

## Objective and data

This component groups PAMAP2 Protocol activity windows by sensor measurements. Activity labels are retained only to summarize clusters after fitting; they are not model inputs. PAMAP2 participants are not necessarily elderly, so these profiles are exploratory and not clinical findings.

## Primary final experiment

The primary experiment contains **5,649 five-second windows** from participants 101–109. Windows are formed within continuous activity segments and do not cross activity changes. Each window starts with 102 statistical features: mean and standard deviation for each of 51 sensor channels.

The notebook then adds **12 acceleration-magnitude features**. For each of the three sensor locations (hand, chest, ankle), it computes the Euclidean magnitude from the three axes for each of two accelerometer ranges (16g and 6g), then calculates the magnitude mean and standard deviation per range. This gives four engineered features per location and 12 total. The final feature count is **102 + 12 = 114**.

The 114 features are standardized, reduced with PCA to five components, then clustered using K-Means (`K=4`, `random_state=42`, `n_init=10`). The five components retain **53.58%** of the feature variance. The **0.3919 silhouette** is an internal score computed on this full fitted dataset in five-dimensional PCA space; it is not a held-out score or predictive accuracy.

### Final cluster interpretation

These interpretations summarize the composition in the primary final CSV outputs. Cluster numbers are arbitrary identifiers.

- **Cluster 0:** High-intensity activities, primarily running and rope jumping.
- **Cluster 1:** Mixed, transient, stationary and household activities.
- **Cluster 2:** Dynamic daily activities, including walking, cycling, Nordic walking and stair activities.
- **Cluster 3:** Predominantly lying/resting.

## Additional experiments

- **Independent-window experiment:** 5,741 fixed, non-overlapping five-second windows, formed within each participant without using activity changes as boundaries. It uses the same 102 original statistics and 12 magnitude features, followed by standardization, five-component PCA and K-Means with K=4. Its **0.3912 silhouette** is also an internal score on the fitted dataset, not predictive validation. Windows can contain multiple activities; the majority activity is kept only for interpretation. The count differs from the primary experiment because their window boundaries differ.
- **Five-seed stability experiment:** K-Means was refit on the primary five-component PCA data with seeds 0, 21, 42, 60 and 100. Internal silhouette values were 0.391887, 0.391887, 0.391887, 0.391920 and 0.391920 (mean 0.391900; standard deviation 0.000018). This measures sensitivity to initialization on the same data, not generalization to new participants.
- **Leave-One-Participant-Out (LOPO):** In each of nine folds, the scaler, five-component PCA and K-Means are fit on eight participants; the remaining participant is transformed and assigned to clusters. The notebook calculates each represented held-out cluster's purity as its largest activity-composition percentage, then averages those cluster-level values across all held-out participants. The reported mean is **60.94%**. It is a descriptive cluster-composition measure, not classification accuracy; cluster IDs across folds are not aligned activity labels. Participant 109 has only 16 windows in the independent-window experiment, so its result is especially uncertain.

## Feature-validity sensitivity analysis

A controlled comparison used the same 5,649 primary windows and order for both feature sets. The original 114-feature recreation reproduced the existing final cluster labels. The alternative excludes all 12 orientation channels and all ±6g accelerometer channels; it retains 30 channels (temperature, ±16g acceleration, gyroscope and magnetometer), computes their mean and sample standard deviation (60 features), then adds the ±16g three-axis acceleration-magnitude mean and sample standard deviation at each of hand, chest and ankle (6 features; **66 total**).

Both sets use StandardScaler, five-component PCA and K-Means (`K=4`, `random_state=42`, `n_init=10`). Silhouette uses the same sampled 2,000 row indices, Euclidean distance and random seed 42 for both sets.

| Feature set | Features | PCA variance retained | Internal silhouette in 5D PCA |
|---|---:|---:|---:|
| Original | 114 | 53.58% | 0.391887 (≈0.3919) |
| Alternative | 66 | 56.51% | 0.398966 (≈0.3990) |

Cluster IDs were aligned by maximizing cosine similarity of activity-composition profiles after fitting; labels were not model inputs. The mapping was 0→0, 1→1, 2→2, 3→3, with similarities from 0.999019 to 0.999990. After alignment, 96.03% of windows retain the same assignment. Cluster sizes were 269/2,649/2,369/362 for the original and 270/2,674/2,347/358 for the alternative. The high-intensity, mixed/household, dynamic and resting profiles remain recognizable; the largest composition change is a 3.64 percentage-point increase in transient activity within the resting cluster.

The higher silhouette is not by itself evidence of a more valid model. The 66-feature set avoids channels flagged by PAMAP2 documentation, while the 114-feature result remains the current primary output for traceability. Report both as a sensitivity result; do not replace the existing `final_` CSVs based on this experiment alone.

The reproducible script and all audit outputs are in `sensitivity_audit/`:

- `run_sensitivity_audit.py` — rebuilds both experiments and comparisons from local Protocol files.
- `README.md` — full sensitivity method and results.
- `experiment_summary.csv` — feature counts, PCA variance and silhouette scores.
- `cluster_size_comparison.csv` — composition-based cluster mapping, similarity and counts.
- `activity_composition_comparison.csv` — per-activity percentages and percentage-point changes.
- `alternative_66_feature_definitions.csv` — alternative feature names and definitions.
- `window_cluster_assignments.csv` — original and alternative cluster assignments for each audit window.

## Historical experiments and dashboard outputs

Earlier experiments in the notebook compared other clustering approaches and feature representations. Their figures and outputs are historical; they are not the final enhanced PCA/K-Means results above.

Use these files for the primary historical dashboard analysis:

- `outputs/final_clustered_windows.csv`
- `outputs/final_cluster_sizes.csv`
- `outputs/final_activity_composition.csv`

The CSVs contain saved analysis results, not a fitted real-time clustering pipeline. The final clustered-windows file contains `subject`, `activityID` and `cluster`, but not the 114 model features or a reusable scaler/PCA/K-Means artifact.

## Limitations and conclusion

Silhouette scores describe internal cluster separation only. LOPO purity is descriptive and does not establish activity-class prediction. Cluster IDs are arbitrary and must not be presented as activity labels. PAMAP2 is not elderly-specific, and the analysis does not establish medical diagnosis or clinical usefulness.

The final experiment identifies four exploratory activity profiles from sensor-derived windows. The independent-window experiment produces a similar internal silhouette under a different window construction procedure; it does not demonstrate predictive generalization.
