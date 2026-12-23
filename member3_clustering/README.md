Member 3: Activity Profile Clustering.

\# Member 3 – Activity Profile Clustering



\## 1. Objective



The objective is to identify groups of similar physical activity patterns using unsupervised machine learning on the PAMAP2 Physical Activity Monitoring dataset.



K-Means clustering is used to group sensor-based activity windows without using activity labels during model training.



\## 2. Dataset



\- Dataset: PAMAP2 Physical Activity Monitoring

\- Participants: 9

\- Sampling frequency: 100 Hz

\- Sensor locations: Hand, Chest and Ankle

\- Sensor channels: 51



\## 3. Preprocessing and Feature Extraction



1\. Loaded the Protocol data for all participants.

2\. Inspected missing values and sensor data.

3\. Divided sensor readings into consecutive 5-second windows.

4\. Extracted the mean and standard deviation for each of the 51 sensor channels.

5\. Generated 102 statistical features per window.

6\. Applied StandardScaler to standardise the features.



Two experiments were conducted:



\- Original experiment: Windows were created within continuous activity segments.

\- Independent-window experiment: Fixed-length windows were created independently of activity transitions.



The independent-window experiment was used to validate the stability of the clustering results.



\## 4. Clustering Methodology



Algorithms evaluated:



\- K-Means

\- Agglomerative Clustering

\- Gaussian Mixture Model



K-Means was selected for the final exploratory analysis.



The number of clusters was investigated using the Elbow Method and Silhouette Score.



K=4 was retained for its interpretability, although K=2 achieved the highest silhouette score.



\## 5. Independent Experiment Results



| Metric | Result |

|---|---:|

| Windows | 5,741 |

| Features | 102 |

| Selected clusters | 4 |

| K=2 silhouette | 0.1778 |

| K=4 silhouette | 0.1734 |

| PCA explained variance | 34.64% |



\### Cluster interpretations



\- Cluster 0: Resting profile, predominantly lying.

\- Cluster 1: Dynamic daily activities such as walking, Nordic walking and stair climbing.

\- Cluster 2: High-intensity activities, predominantly running and rope jumping.

\- Cluster 3: Stationary and mixed activities such as sitting, standing and ironing.



Activity labels were used only for post-clustering interpretation, not as K-Means input features.



\## 6. Output Files



The `outputs/` directory contains:



\- `clustered\_activity\_windows.csv`

\- `cluster\_summary.csv`

\- `participant\_cluster\_distribution.csv`

\- `independent\_clustered\_windows.csv`

\- `independent\_cluster\_summary.csv`

\- `independent\_participant\_distribution.csv`

\- `independent\_clusters\_pca.png`

\- `independent\_activity\_composition\_heatmap.png`

\- `independent\_participant\_distribution.png`

\- `activity\_composition\_heatmap.png`



\## 7. Dashboard Integration



The independent experiment outputs are recommended as the primary dashboard data.



Suggested dashboard components:



1\. Total number of activity windows.

2\. Number of windows per cluster.

3\. Activity composition across clusters.

4\. PCA scatter plot of clusters.

5\. Cluster distribution across participants.



\## 8. Limitations



\- Silhouette scores indicate modest cluster separation.

\- PCA represents only 34.64% of the total variance in two dimensions.

\- Participant 109 has substantially fewer recordings than the other participants.

\- Cluster IDs are arbitrary identifiers, not activity labels.

\- The participant distribution is descriptive and does not establish generalisation to unseen participants.

\- Fixed windows may contain multiple activities; the majority activity label is retained only for interpretation.


## Final Model and Validation

### Best Clustering Configuration

The final clustering model uses K-Means with four clusters after applying PCA to the enhanced sensor feature set.

| Parameter | Value |
|---|---|
| Dataset | PAMAP2 |
| Participants | Subject 101–109 |
| Original sensor features | 102 |
| Engineered magnitude features | 12 |
| Total features | 114 |
| PCA components | 5 |
| Variance retained | 53.58% |
| Clustering algorithm | K-Means |
| Number of clusters | 4 |
| Silhouette score | 0.3919 |

### Independent-Window Validation

The clustering approach was evaluated using fixed-length windows that did not use activity transitions as window boundaries.

- Independent-window silhouette score: **0.3912**
- The result is close to the original best score of 0.3919.
- This indicates consistency across the two windowing approaches.

### Leave-One-Participant-Out Validation

A Leave-One-Participant-Out (LOPO) experiment was conducted using all nine participants.

For each round:
1. Eight participants were used to fit the scaler, PCA transformation, and K-Means model.
2. The remaining participant was held out.
3. The fitted transformations and clustering model were used to assign clusters to the held-out participant.

Average cluster purity across the held-out participants: **60.94%**.

### Cluster Interpretation

The four activity profiles were interpreted using their dominant activity composition:

- High-intensity activities: Running and rope jumping.
- Stationary and household activities: Sitting, standing, ironing, and other activities.
- Dynamic daily activities: Walking, Nordic walking, stair climbing, and vacuum cleaning.
- Resting activities: Predominantly lying.

Cluster numbers are arbitrary and may differ between independently fitted models.

### Limitations

- The silhouette score is calculated in the five-dimensional PCA space.
- PCA retains 53.58% of the original feature variance.
- Cluster purity is a descriptive measure, not classification accuracy.
- Subject 109 has only 16 independent windows, so its validation results are less reliable.
- Activity labels were used for post-clustering interpretation, not for training the clustering model.



\## 9. Conclusion



The K-Means model identified four exploratory activity profiles from wearable sensor features. The independent-window experiment produced similar silhouette scores to the original experiment, supporting the stability of the observed clustering structure under the two windowing approaches.

