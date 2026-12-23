"""Reproduce the controlled PAMAP2 clustering feature sensitivity audit.

Run from any working directory with the project Python environment:
    python member3_clustering/sensitivity_audit/run_sensitivity_audit.py

Writes only to member3_clustering/sensitivity_audit/. The original notebook,
artifacts, and member3_clustering/outputs/ are not changed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "PAMAP2" / "PAMAP2_Dataset" / "Protocol"
OUT = Path(__file__).resolve().parent
WINDOW_SIZE = 500
RANDOM_STATE = 42
N_CLUSTERS = 4
PCA_COMPONENTS = 5

PAMAP_COLUMNS = [
    "timestamp", "activityID", "heart_rate",
    *[f"hand_{i}" for i in range(1, 18)],
    *[f"chest_{i}" for i in range(1, 18)],
    *[f"ankle_{i}" for i in range(1, 18)],
]
SENSORS = ("hand", "chest", "ankle")
ALL_SENSOR_COLUMNS = [f"{sensor}_{i}" for sensor in SENSORS for i in range(1, 18)]
RETAINED_CHANNELS = [
    f"{sensor}_{i}"
    for sensor in SENSORS
    for i in [1, 2, 3, 4, 8, 9, 10, 11, 12, 13]
]


def read_windows():
    """Match notebook cell 14: 500-row windows within activity segments."""
    files = sorted(DATA.glob("subject*.dat"))
    if len(files) != 9:
        raise FileNotFoundError(f"Expected 9 Protocol subject files in {DATA}; found {len(files)}")

    rows = []
    for path in files:
        subject = int(path.stem.removeprefix("subject"))
        df = pd.read_csv(path, sep=r"\s+", header=None, names=PAMAP_COLUMNS)
        df["subject"] = subject
        df["segment_id"] = df["activityID"].ne(df["activityID"].shift()).cumsum()

        for segment_id, segment in df.groupby("segment_id", sort=True):
            for start in range(0, len(segment) - WINDOW_SIZE + 1, WINDOW_SIZE):
                window = segment.iloc[start : start + WINDOW_SIZE]
                row = {"subject": subject, "activityID": window["activityID"].iloc[0], "segment_id": segment_id}

                # Match notebook order and pandas defaults (skip NaN; sample std).
                for col in ALL_SENSOR_COLUMNS:
                    row[f"{col}_mean"] = window[col].mean()
                    row[f"{col}_std"] = window[col].std()

                # Match notebook magnitude handling: require all three axes for
                # each row's magnitude, then pandas mean/std skip missing rows.
                for sensor in SENSORS:
                    for range_name, axes in (("16g", (2, 3, 4)), ("6g", (5, 6, 7))):
                        axis_cols = [f"{sensor}_{axis}" for axis in axes]
                        magnitude = np.sqrt(window[axis_cols].pow(2).sum(axis=1, min_count=3))
                        row[f"{sensor}_{range_name}_mag_mean"] = magnitude.mean()
                        row[f"{sensor}_{range_name}_mag_std"] = magnitude.std()

                rows.append(row)

    return pd.DataFrame(rows)


def feature_names(base_channels, include_6g_magnitude):
    names = []
    for col in base_channels:
        names.extend((f"{col}_mean", f"{col}_std"))
    for sensor in SENSORS:
        ranges = ("16g", "6g") if include_6g_magnitude else ("16g",)
        for range_name in ranges:
            names.extend((f"{sensor}_{range_name}_mag_mean", f"{sensor}_{range_name}_mag_std"))
    return names


def fit_experiment(frame, name, base_channels, include_6g_magnitude):
    cols = feature_names(base_channels, include_6g_magnitude)
    expected = 114 if include_6g_magnitude else 66
    if len(cols) != expected:
        raise AssertionError(f"{name}: expected {expected} features, got {len(cols)}")
    values = frame[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad = frame[cols].columns[~np.isfinite(values).all(axis=0)].tolist()
        raise ValueError(f"{name}: non-finite window features remain: {bad}")

    scaled = StandardScaler().fit_transform(values)
    pca = PCA(n_components=PCA_COMPONENTS)
    projected = pca.fit_transform(scaled)
    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(projected)
    silhouette = silhouette_score(projected, labels, sample_size=2000, random_state=RANDOM_STATE)
    composition = pd.crosstab(
        pd.Series(labels, index=frame.index, name="cluster"),
        frame["activityID"],
        normalize="index",
    ) * 100
    return {
        "name": name,
        "features": cols,
        "labels": labels,
        "pca_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(silhouette),
        "composition": composition,
        "sizes": pd.Series(labels).value_counts().sort_index(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = read_windows()
    if len(frame) != 5649:
        raise AssertionError(f"Primary boundary reconstruction yielded {len(frame)} windows, expected 5649")

    # The notebook's original 114 features are 51 channels × mean/std plus
    # 3 locations × 2 accelerometer ranges × magnitude mean/std.
    original = fit_experiment(frame, "Original 114", ALL_SENSOR_COLUMNS, True)
    alternative = fit_experiment(frame, "Alternative 66", RETAINED_CHANNELS, False)

    frame["cluster_original"] = original["labels"]
    frame["cluster_alternative"] = alternative["labels"]

    # Align cluster labels by maximum cosine similarity between activity
    # composition profiles. IDs are never compared as if they were equivalent.
    co = (pd.crosstab(frame["cluster_original"], frame["activityID"], normalize="index") * 100).reindex(columns=sorted(frame.activityID.unique()), fill_value=0)
    ca = (pd.crosstab(frame["cluster_alternative"], frame["activityID"], normalize="index") * 100).reindex(columns=co.columns, fill_value=0)
    a = co.to_numpy(float)
    b = ca.to_numpy(float)
    similarity = (a @ b.T) / (np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :])
    rows, cols = linear_sum_assignment(-similarity)
    mapping = dict(zip(rows.tolist(), cols.tolist()))

    summary = pd.DataFrame([
        {"experiment": exp["name"], "windows": len(frame), "features": len(exp["features"]),
         "pca_components": PCA_COMPONENTS, "pca_explained_variance": exp["pca_variance"],
         "kmeans_k": N_CLUSTERS, "silhouette_sampled_pca": exp["silhouette"],
         "silhouette_sample_size": 2000, "random_state": RANDOM_STATE}
        for exp in (original, alternative)
    ])
    summary.to_csv(OUT / "experiment_summary.csv", index=False)

    size_rows = []
    composition_rows = []
    activity_ids = sorted(frame.activityID.unique())
    for old_id, new_id in sorted(mapping.items()):
        size_rows.append({
            "original_cluster": old_id,
            "alternative_cluster_matched_by_composition": new_id,
            "composition_cosine_similarity": similarity[old_id, new_id],
            "original_windows": int((frame.cluster_original == old_id).sum()),
            "alternative_windows": int((frame.cluster_alternative == new_id).sum()),
        })
        for activity_id in activity_ids:
            old_pct = float(co.loc[old_id, activity_id])
            new_pct = float(ca.loc[new_id, activity_id])
            composition_rows.append({
                "original_cluster": old_id,
                "alternative_cluster_matched_by_composition": new_id,
                "activityID": activity_id,
                "original_percent": old_pct,
                "alternative_percent": new_pct,
                "difference_percentage_points": new_pct - old_pct,
            })
    pd.DataFrame(size_rows).to_csv(OUT / "cluster_size_comparison.csv", index=False)
    pd.DataFrame(composition_rows).to_csv(OUT / "activity_composition_comparison.csv", index=False)

    definitions = pd.DataFrame({
        "feature": alternative["features"],
        "definition": [
            f"{col.rsplit('_', 1)[0]} {col.rsplit('_', 1)[1]} over 500-row activity-segment window"
            if not "_mag_" in col else col.replace("_mag_", " acceleration magnitude ").replace("_mean", " window mean").replace("_std", " window sample standard deviation")
            for col in alternative["features"]
        ],
    })
    definitions.to_csv(OUT / "alternative_66_feature_definitions.csv", index=False)

    # Save only this audit's aligned labels, never existing final outputs.
    frame[["subject", "activityID", "segment_id", "cluster_original", "cluster_alternative"]].to_csv(
        OUT / "window_cluster_assignments.csv", index=False
    )
    print(summary.to_string(index=False))
    print("\nCluster correspondence (activity-composition cosine):")
    print(pd.DataFrame(size_rows).to_string(index=False))
    print(f"\nWrote sensitivity audit files under {OUT}")


if __name__ == "__main__":
    main()
