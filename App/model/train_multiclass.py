import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ModuleNotFoundError:
    SMOTE = None
    ImbPipeline = None
    HAS_IMBLEARN = False


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset.csv"
MODEL_PATH = ROOT / "best_model.joblib"
METRICS_PATH = ROOT / "training_metrics.json"
TARGET_COL = "Code Smell_labeled"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")
    return df


def pick_smote_k(y_train: pd.Series) -> int:
    min_count = y_train.value_counts().min()
    if min_count <= 1:
        raise ValueError("SMOTE requires at least 2 samples in each class in the training split.")
    return int(min(5, min_count - 1))


def random_oversample(X_train: pd.DataFrame, y_train: pd.Series):
    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train.values
    max_count = y_train.value_counts().max()

    balanced_parts = []
    for label, group in train_df.groupby(TARGET_COL):
        if len(group) < max_count:
            group = resample(group, replace=True, n_samples=max_count, random_state=42)
        balanced_parts.append(group)

    balanced_df = pd.concat(balanced_parts, ignore_index=True).sample(frac=1.0, random_state=42)
    X_balanced = balanced_df.drop(columns=[TARGET_COL])
    y_balanced = balanced_df[TARGET_COL].astype(int)
    return X_balanced, y_balanced


def train_and_evaluate(model_name: str, estimator, X_train, X_test, y_train, y_test):
    if HAS_IMBLEARN:
        smote_k = pick_smote_k(y_train)
        pipeline = ImbPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42, k_neighbors=smote_k)),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        balancing = f"smote(k={smote_k})"
    else:
        X_balanced, y_balanced = random_oversample(X_train, y_train)
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_balanced, y_balanced)
        y_pred = pipeline.predict(X_test)
        balancing = "random_oversample"

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "balancing_method": balancing,
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }
    return model_name, pipeline, metrics


def main():
    print(f"Loading dataset from: {DATA_PATH}")
    df = load_data(DATA_PATH)
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    results = {}
    best_name = None
    best_pipeline = None
    best_metrics = None
    best_score = -1.0

    for name, estimator in candidates.items():
        print(f"Training {name}...")
        model_name, pipeline, metrics = train_and_evaluate(
            name, estimator, X_train, X_test, y_train, y_test
        )
        results[model_name] = metrics
        print(
            f"  {model_name}: accuracy={metrics['accuracy']:.4f}, "
            f"f1_macro={metrics['f1_macro']:.4f}, f1_weighted={metrics['f1_weighted']:.4f}"
        )

        if metrics["f1_macro"] > best_score:
            best_score = metrics["f1_macro"]
            best_name = model_name
            best_pipeline = pipeline
            best_metrics = metrics

    label_map = {int(label): f"Label {int(label)}" for label in sorted(y.unique().tolist())}
    bundle = {
        "model": best_pipeline,
        "target_column": TARGET_COL,
        "feature_columns": X.columns.tolist(),
        "label_map": label_map,
        "model_name": best_name,
        "metrics": {
            "selected_model": best_name,
            "selected_model_metrics": best_metrics,
            "all_models": results,
            "num_classes": int(y.nunique()),
            "num_rows": int(len(df)),
        },
        "is_multiclass": True,
    }

    joblib.dump(bundle, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(bundle["metrics"], f, indent=2)

    print(f"\nSaved best model ({best_name}) to: {MODEL_PATH}")
    print(f"Saved training metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
