import json
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATASET_PATH = Path(
    r"C:\Users\roger\.gemini\antigravity\brain\61760b1b-f7bc-4575-b333-827cafc2736d\scratch\polymer_dataset.csv"
)
OUT_DIR = Path(r"C:\Users\roger\.gemini\antigravity\scratch\biotech-polymer-ml-app\data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading full dataset (350,120 rows)...")
df = pd.read_csv(DATASET_PATH)
print("Shape:", df.shape)
print("Unique names:", df["names"].nunique())
print("Top 10 names:\n", df["names"].value_counts().head(10))
print("Unique end_group:", df["end_group"].nunique())
print("Top 10 end_group:\n", df["end_group"].value_counts().head(10))

# Target exactly as defined in the notebook (Cell 7)
mediana_tsy = float(df["TS_y"].median())
df["alto_limite_elastico"] = (df["TS_y"] > mediana_tsy).astype(int)
print(f"\nMedian TS_y threshold: {mediana_tsy:.6f}")
print("Target balance:\n", df["alto_limite_elastico"].value_counts(normalize=True))

num_cols_all = [
    "comp", "Tg", "Tm", "Td", "YM", "TS_y", "TS_b", "eps_b",
    "perm_O2", "perm_CO2", "perm_He", "perm_N2", "perm_CH4", "perm_H2"
]
feature_cols = [c for c in num_cols_all if c != "TS_y"]

# Check correlations with TS_y and target
corr = df[num_cols_all + ["alto_limite_elastico"]].corr()
print("\nTop correlations with TS_y:")
print(corr["TS_y"].sort_values(ascending=False))

# Train/test split (80/20 stratified, random_state=42 — matching notebook Cell 12)
X = df[feature_cols].copy()
y = df["alto_limite_elastico"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Benchmark clean (leakage-free) models on 10,000 sample (fast comparison) + full dataset for top model
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 1. Clean comparative benchmark (same model families as notebook Cell 13-14, without TS_y leakage)
sample_n = 15000
eval_n = 5000
models_bench = {
    "HistGradientBoosting": (HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, max_depth=18, random_state=42, n_jobs=-1), False),
    "Extra Trees": (ExtraTreesClassifier(n_estimators=100, max_depth=18, random_state=42, n_jobs=-1), False),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), False),
    "KNeighborsClassifier": (KNeighborsClassifier(n_neighbors=7, n_jobs=-1), True),
    "Decision Tree": (DecisionTreeClassifier(max_depth=14, random_state=42), False),
    "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
    "SGDClassifier": (SGDClassifier(loss="log_loss", random_state=42), True),
    "Naive Bayes (GaussianNB)": (GaussianNB(), True),
}

clean_benchmark = []
print("\n=== LEAKAGE-FREE BENCHMARK (excluding TS_y) ===")
for name, (clf, needs_scale) in models_bench.items():
    t0 = time.time()
    Xtr = X_train_sc[:sample_n] if needs_scale else X_train.iloc[:sample_n].values
    Xte = X_test_sc[:eval_n] if needs_scale else X_test.iloc[:eval_n].values
    clf.fit(Xtr, y_train[:sample_n])
    elapsed = time.time() - t0
    preds = clf.predict(Xte)
    probs = clf.predict_proba(Xte)[:, 1]
    row = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test[:eval_n], preds)), 4),
        "precision": round(float(precision_score(y_test[:eval_n], preds)), 4),
        "recall": round(float(recall_score(y_test[:eval_n], preds)), 4),
        "f1_score": round(float(f1_score(y_test[:eval_n], preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test[:eval_n], probs)), 4),
        "train_time_s": round(float(elapsed), 3),
    }
    clean_benchmark.append(row)
    print(f"{name:26s} | Acc={row['accuracy']:.4f} | F1={row['f1_score']:.4f} | AUC={row['roc_auc']:.4f} | {row['train_time_s']}s")

clean_benchmark.sort(key=lambda r: (r["roc_auc"], r["f1_score"]), reverse=True)

# 2. Train FINAL production model on FULL 280,096 training rows: HistGradientBoostingClassifier
# (#1 model from notebook & clean benchmark)
print("\nTraining FULL-DATASET HistGradientBoostingClassifier (280,096 rows)...")
t0 = time.time()
final_model = HistGradientBoostingClassifier(
    max_iter=120,
    max_leaf_nodes=31,
    learning_rate=0.08,
    min_samples_leaf=30,
    l2_regularization=0.1,
    random_state=42,
)
final_model.fit(X_train.values, y_train)
full_train_time = time.time() - t0

probs_full = final_model.predict_proba(X_test.values)[:, 1]
preds_full = (probs_full >= 0.5).astype(int)

full_metrics = {
    "model_name": "HistGradientBoostingClassifier",
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "n_features": len(feature_cols),
    "feature_cols": feature_cols,
    "threshold_tsy_median": mediana_tsy,
    "accuracy": round(float(accuracy_score(y_test, preds_full)), 5),
    "precision": round(float(precision_score(y_test, preds_full)), 5),
    "recall": round(float(recall_score(y_test, preds_full)), 5),
    "f1_score": round(float(f1_score(y_test, preds_full)), 5),
    "roc_auc": round(float(roc_auc_score(y_test, probs_full)), 5),
    "train_time_s": round(float(full_train_time), 3),
    "confusion_matrix": confusion_matrix(y_test, preds_full).tolist(),
}
print("\n=== FULL-DATASET PRODUCTION MODEL METRICS (70,024 test rows) ===")
print(json.dumps(full_metrics, indent=2))

# Compute ROC curve points (downsampled to ~80 points for smooth plotting)
fpr, tpr, _ = roc_curve(y_test, probs_full)
roc_idx = np.linspace(0, len(fpr) - 1, 80, dtype=int)
full_metrics["roc_curve"] = {
    "fpr": [round(float(fpr[i]), 5) for i in roc_idx],
    "tpr": [round(float(tpr[i]), 5) for i in roc_idx],
}

# Permutation feature importance on a 10,000 test subset
rng = np.random.RandomState(42)
imp_idx = rng.choice(len(X_test), size=10000, replace=False)
X_imp = X_test.values[imp_idx]
y_imp = y_test[imp_idx]
base_auc = roc_auc_score(y_imp, final_model.predict_proba(X_imp)[:, 1])
importances = []
for j, col in enumerate(feature_cols):
    X_perm = X_imp.copy()
    rng.shuffle(X_perm[:, j])
    perm_auc = roc_auc_score(y_imp, final_model.predict_proba(X_perm)[:, 1])
    importances.append({
        "feature": col,
        "auc_drop": round(float(max(0.0, base_auc - perm_auc)), 5),
    })
total_drop = sum(x["auc_drop"] for x in importances) or 1.0
for x in importances:
    x["relative_pct"] = round(100.0 * x["auc_drop"] / total_drop, 2)
importances.sort(key=lambda x: x["auc_drop"], reverse=True)
full_metrics["feature_importance"] = importances
print("\nFeature importances (permutation AUC drop):")
for x in importances:
    print(f"  {x['feature']:10s}: drop={x['auc_drop']:.5f} ({x['relative_pct']:5.1f}%)")

# 3. Export HistGradientBoostingClassifier to portable version-independent JSON
# and verify EXACT numerical match against sklearn predict_proba!
trees_export = []
for pred_list in final_model._predictors:
    tree = pred_list[0]
    nodes = tree.nodes
    trees_export.append({
        "feat": [int(n["feature_idx"]) for n in nodes],
        "thresh": [round(float(n["num_threshold"]), 7) for n in nodes],
        "val": [round(float(n["value"]), 7) for n in nodes],
        "left": [int(n["left"]) for n in nodes],
        "right": [int(n["right"]) for n in nodes],
        "leaf": [int(n["is_leaf"]) for n in nodes],
    })

baseline = float(np.ravel(final_model._baseline_prediction)[0])

model_payload = {
    "model_type": "HistGradientBoostingClassifier",
    "feature_cols": feature_cols,
    "threshold_tsy_median": mediana_tsy,
    "baseline": round(baseline, 8),
    "trees": trees_export,
    "feature_stats": {
        col: {
            "min": round(float(df[col].min()), 5),
            "p05": round(float(df[col].quantile(0.05)), 5),
            "p25": round(float(df[col].quantile(0.25)), 5),
            "median": round(float(df[col].median()), 5),
            "mean": round(float(df[col].mean()), 5),
            "std": round(float(df[col].std()), 5),
            "p75": round(float(df[col].quantile(0.75)), 5),
            "p95": round(float(df[col].quantile(0.95)), 5),
            "max": round(float(df[col].max()), 5),
        }
        for col in num_cols_all
    },
}

# Verify portable inference matches sklearn predict_proba!
def predict_proba_portable(payload, X_arr):
    X_arr = np.asarray(X_arr, dtype=np.float64)
    n = X_arr.shape[0]
    raw = np.full(n, payload["baseline"], dtype=np.float64)
    for t in payload["trees"]:
        feat = t["feat"]
        thresh = t["thresh"]
        val = t["val"]
        left = t["left"]
        right = t["right"]
        leaf = t["leaf"]
        for i in range(n):
            node = 0
            while not leaf[node]:
                if X_arr[i, feat[node]] <= thresh[node]:
                    node = left[node]
                else:
                    node = right[node]
            raw[i] += val[node]
    return 1.0 / (1.0 + np.exp(-raw))

check_X = X_test.values[:500]
sk_p = final_model.predict_proba(check_X)[:, 1]
pt_p = predict_proba_portable(model_payload, check_X)
max_diff = float(np.max(np.abs(sk_p - pt_p)))
print(f"\nPortable JSON inference verification max abs diff vs sklearn: {max_diff:.2e}")
assert max_diff < 1e-4, f"Inference mismatch too large: {max_diff}"

# Save gzipped model JSON
model_gz_path = OUT_DIR / "model_hgb.json.gz"
with gzip.open(model_gz_path, "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(model_payload, f, separators=(",", ":"))
print(f"Saved portable model to {model_gz_path} ({model_gz_path.stat().st_size / 1024:.1f} KB)")

# 4. Build comprehensive EDA summary JSON (exact stats over ALL 350,120 rows)
histograms = {}
for col in num_cols_all:
    counts, edges = np.histogram(df[col].values, bins=35)
    # Also split by target class for rich EDA comparison
    c0, _ = np.histogram(df.loc[df["alto_limite_elastico"] == 0, col].values, bins=edges)
    c1, _ = np.histogram(df.loc[df["alto_limite_elastico"] == 1, col].values, bins=edges)
    histograms[col] = {
        "edges": [round(float(e), 4) for e in edges],
        "counts_all": [int(c) for c in counts],
        "counts_class0": [int(c) for c in c0],
        "counts_class1": [int(c) for c in c1],
    }

# Boxplot quantiles by target for all key variables (Cell 9 + extra)
boxplots = {}
for col in ["Tg", "Tm", "Td", "YM", "TS_y", "TS_b", "eps_b", "perm_O2", "perm_CO2"]:
    boxplots[col] = {}
    for cls in [0, 1]:
        s = df.loc[df["alto_limite_elastico"] == cls, col]
        boxplots[col][str(cls)] = {
            "min": round(float(s.min()), 4),
            "q1": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "q3": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        }

# Exact original notebook benchmark table (Cell 13-14) for full transparency
notebook_benchmark = [
    {"model": "HistGradientBoosting", "accuracy": 1.0000, "precision": 1.0000, "recall": 1.0000, "f1_score": 1.0000, "roc_auc": 1.0000, "train_time_s": 2.820},
    {"model": "Decision Tree", "accuracy": 1.0000, "precision": 1.0000, "recall": 1.0000, "f1_score": 1.0000, "roc_auc": 1.0000, "train_time_s": 0.026},
    {"model": "Gradient Boosting", "accuracy": 1.0000, "precision": 1.0000, "recall": 1.0000, "f1_score": 1.0000, "roc_auc": 1.0000, "train_time_s": 2.353},
    {"model": "Random Forest", "accuracy": 0.9995, "precision": 1.0000, "recall": 0.9990, "f1_score": 0.9995, "roc_auc": 1.0000, "train_time_s": 1.470},
    {"model": "XGBoost", "accuracy": 0.9970, "precision": 0.9971, "recall": 0.9971, "f1_score": 0.9971, "roc_auc": 1.0000, "train_time_s": 0.596},
    {"model": "SGDClassifier", "accuracy": 0.9865, "precision": 0.9855, "recall": 0.9883, "f1_score": 0.9869, "roc_auc": 0.9989, "train_time_s": 0.074},
    {"model": "Logistic Regression", "accuracy": 0.9840, "precision": 0.9816, "recall": 0.9874, "f1_score": 0.9845, "roc_auc": 0.9988, "train_time_s": 0.312},
    {"model": "Extra Trees", "accuracy": 0.9790, "precision": 0.9786, "recall": 0.9805, "f1_score": 0.9796, "roc_auc": 0.9979, "train_time_s": 1.017},
    {"model": "SVC (RBF kernel)", "accuracy": 0.9755, "precision": 0.9711, "recall": 0.9815, "f1_score": 0.9763, "roc_auc": 0.9972, "train_time_s": 4.356},
    {"model": "KNeighborsClassifier", "accuracy": 0.9530, "precision": 0.9578, "recall": 0.9504, "f1_score": 0.9541, "roc_auc": 0.9896, "train_time_s": 0.010},
    {"model": "Naive Bayes (GaussianNB)", "accuracy": 0.6885, "precision": 0.6806, "recall": 0.7422, "f1_score": 0.7101, "roc_auc": 0.7610, "train_time_s": 0.029},
]

# Representative real polymer presets from the dataset (High, Borderline, Low elastic limit)
presets = []
df_with_prob = df.sample(n=5000, random_state=7).copy()
df_with_prob["pred_prob"] = final_model.predict_proba(df_with_prob[feature_cols].values)[:, 1]

preset_specs = [
    ("Polímero Rígido de Alto Desempeño (Alta Probabilidad)", (df_with_prob["pred_prob"] > 0.97) & (df_with_prob["YM"] > 1500)),
    ("Copolímero en Zona de Transición (Caso Frontera)", (df_with_prob["pred_prob"] >= 0.44) & (df_with_prob["pred_prob"] <= 0.58)),
    ("Elastómero / Polímero Flexible (Baja Probabilidad)", (df_with_prob["pred_prob"] < 0.04) & (df_with_prob["eps_b"] > 200)),
    ("Polímero de Alta Barrera Térmica (Tg y Td elevados)", (df_with_prob["Tg"] > 330) & (df_with_prob["Td"] > 590)),
]
for label, mask in preset_specs:
    sub = df_with_prob[mask]
    if len(sub) > 0:
        r = sub.iloc[0]
        presets.append({
            "label": label,
            "names": str(r["names"]),
            "smiles": str(r["smiles"]),
            "actual_TS_y": round(float(r["TS_y"]), 2),
            "actual_class": int(r["alto_limite_elastico"]),
            "values": {c: round(float(r[c]), 4) for c in feature_cols},
        })

eda_summary = {
    "dataset_info": {
        "rows": int(df.shape[0]),
        "columns": 19,
        "duplicates": int(df.duplicated().sum()),
        "nulls": int(df.isnull().sum().sum()),
        "numeric_columns": num_cols_all,
        "categorical_columns": ["smiles", "num_side", "num_back", "end_group", "names"],
        "class_balance": {
            "class_0_count": int((df["alto_limite_elastico"] == 0).sum()),
            "class_1_count": int((df["alto_limite_elastico"] == 1).sum()),
            "class_0_pct": 50.0,
            "class_1_pct": 50.0,
        },
        "target_threshold_TS_y": round(mediana_tsy, 4),
        "unique_names": int(df["names"].nunique()),
        "unique_end_group": int(df["end_group"].nunique()),
        "top_names": {str(k): int(v) for k, v in df["names"].value_counts().head(12).items()},
        "top_end_groups": {str(k): int(v) for k, v in df["end_group"].value_counts().head(10).items()},
    },
    "describe": model_payload["feature_stats"],
    "correlation_matrix": {
        "columns": num_cols_all + ["alto_limite_elastico"],
        "values": [[round(float(v), 3) for v in row] for row in corr.values],
    },
    "histograms": histograms,
    "boxplots": boxplots,
    "notebook_benchmark": notebook_benchmark,
    "clean_benchmark": clean_benchmark,
    "production_model": full_metrics,
    "presets": presets,
}

eda_path = OUT_DIR / "eda_summary.json"
with open(eda_path, "w", encoding="utf-8") as f:
    json.dump(eda_summary, f, separators=(",", ":"))
print(f"Saved EDA summary to {eda_path} ({eda_path.stat().st_size / 1024:.1f} KB)")

# 5. Export stratified 1,500-row sample CSV for interactive scatter / pairplot / boxplot / explorer
sample_df = pd.concat(
    [df[df["alto_limite_elastico"] == c].sample(n=750, random_state=42) for c in (0, 1)],
    ignore_index=True,
)
keep_cols = num_cols_all + ["alto_limite_elastico", "names", "end_group", "smiles"]
sample_df = sample_df[keep_cols]
for c in num_cols_all:
    sample_df[c] = sample_df[c].round(4)

sample_csv_path = OUT_DIR / "sample_polymers.csv"
sample_df.to_csv(sample_csv_path, index=False)
print(f"Saved interactive sample CSV to {sample_csv_path} ({sample_csv_path.stat().st_size / 1024:.1f} KB)")
print("ALL DONE!")
