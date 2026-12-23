# PAMAP2 Clustering Feature-Validity Sensitivity Audit

## Reproducibility

Run from the project root with the project environment:

```sh
.venv/bin/python member3_clustering/sensitivity_audit/run_sensitivity_audit.py
```

The script reads the nine local PAMAP2 Protocol files and writes only within this directory. It does not edit the clustering notebook, model artifacts, or `member3_clustering/outputs/`.

Both experiments use the notebook's primary 500-reading (five-second), non-overlapping windows, split by participant and activity-change segments. Windows shorter than 500 readings are dropped. Sensor means and sample standard deviations use the same pandas defaults as the notebook (missing values skipped); each magnitude requires all three axes on a raw row, then window mean/std skip missing magnitudes. No imputation is performed. Both fitted feature matrices were finite, and both contain the same 5,649 windows and activity labels.

The original 114-feature recreation exactly reproduced the notebook's primary final cluster assignments and yielded the recorded five-component explained variance (53.58%). For each feature set, the script applies `StandardScaler`, PCA with five components, then `KMeans(n_clusters=4, random_state=42, n_init=10)`. Silhouette uses `sample_size=2000, random_state=42`, matching the notebook. Because silhouette is sampled, small score differences can reflect that sample as well as the representation.

### Alternative feature definition

- **60 statistical features:** mean and sample standard deviation for each of 30 channels: temperature; three ±16g accelerometer axes; three gyroscope axes; and three magnetometer axes at each of hand, chest and ankle.
- **6 magnitude features:** for each sensor location, calculate the Euclidean magnitude from the three ±16g accelerometer axes at each raw reading; retain the window mean and sample standard deviation. No ±6g or orientation channel is used.
- **Total:** 60 + 6 = 66 features.

The original feature set uses mean/std for all 51 sensor channels (102) and mean/std for six acceleration magnitudes (three locations × two ranges; 12), totaling 114.

## Results

| Experiment | Windows | Features | PCA variance retained | Internal silhouette in 5D PCA | K |
|---|---:|---:|---:|---:|---:|
| Original recreation | 5,649 | 114 | 53.58% | 0.391887 (reported as 0.3919) | 4 |
| Alternative | 5,649 | 66 | 56.51% | 0.398966 (reported as 0.3990) | 4 |

The alternative retains 2.92 percentage points more variance and has a silhouette about 0.0071 higher. A higher internal silhouette alone does not establish a more valid or useful model.

### Cluster matching and sizes

Cluster IDs were aligned by maximizing cosine similarity between activity-composition vectors with the Hungarian assignment algorithm. This avoids treating arbitrary IDs as equivalent. The best mapping was 0→0, 1→1, 2→2 and 3→3. Composition cosine similarities range from 0.999019 to 0.999990. After matching, **96.03%** of windows retain the same cluster assignment.

| Matched profile | Original windows | Alternative windows | Dominant activity composition, original → alternative |
|---|---:|---:|---|
| 0: high intensity | 269 | 270 | Running 67.3% → 67.0%; rope jumping 31.6% → 31.9% |
| 1: mixed/household | 2,649 | 2,674 | Other/transient 41.2% → 40.9%; ironing 17.1% → 17.0%; standing 14.1% → 14.0%; sitting 13.2% → 13.4% |
| 2: dynamic | 2,369 | 2,347 | Other/transient 30.4% → 30.0%; walking 19.6% → 19.7%; Nordic walking 15.3% → 15.5%; vacuum cleaning 9.9% → 9.5% |
| 3: resting | 362 | 358 | Lying 97.2% → 95.8%; other/transient 0.6% → 4.2% |

Across every cluster/activity cell, the largest absolute composition change is 3.64 percentage points (cluster 3, other/transient). The high-intensity, mixed/household, dynamic and resting patterns remain recognizable. The main visible composition shift is a small increase in transient windows within the resting profile and a slight reduction in its lying share.

## Recommendation

**Report both as a sensitivity analysis.** The alternative is a scientifically cleaner representation given the dataset documentation's orientation and ±6g cautions, while the original remains necessary to preserve the existing project result and make the comparison traceable. The stable compositions suggest the four broad interpretations do not depend materially on the excluded channels. Do not replace the existing final outputs based on this audit alone; any future primary-result change should be reviewed and handled as a separate update.

## Generated files

- `run_sensitivity_audit.py` – reproducible experiment script.
- `README.md` – method, results and interpretation.
- `experiment_summary.csv` – feature count, PCA variance and silhouette by experiment.
- `cluster_size_comparison.csv` – matched IDs, cosine similarity and window counts.
- `activity_composition_comparison.csv` – per-activity percentages and percentage-point differences for matched profiles.
- `alternative_66_feature_definitions.csv` – names and definitions of all alternative features.
- `window_cluster_assignments.csv` – window-level original and alternative assignments for this audit only.
