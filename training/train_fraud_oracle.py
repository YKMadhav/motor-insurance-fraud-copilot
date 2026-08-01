from pathlib import Path
import joblib
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)

from sklearn.model_selection import train_test_split

from preprocess import clean_dataframe
from preprocess import encode_dataframe


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET = BASE_DIR / "datasets" / "fraud_oracle.csv"

MODEL_DIR = BASE_DIR / "models" / "fraud_oracle"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "FraudFound_P"

DROP_COLUMNS = [
    "PolicyNumber",
    "RepNumber",
]

print("=" * 50)
print("Loading Fraud Oracle Dataset...")
print("=" * 50)

df = pd.read_csv(DATASET)

df = clean_dataframe(df)

df = df.drop(columns=DROP_COLUMNS)

df, encoders = encode_dataframe(df)

X = df.drop(columns=[TARGET])

y = df[TARGET]

feature_columns = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nApplying SMOTE...")

smote = SMOTE(
    sampling_strategy="auto",
    random_state=42,
    k_neighbors=5,
)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

print(f"Balanced Training Shape : {X_train.shape}")

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=600,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(
        y_test,
        pred,
        zero_division=0,
    ),
    "recall": recall_score(
        y_test,
        pred,
        zero_division=0,
    ),
    "f1": f1_score(
        y_test,
        pred,
        zero_division=0,
    ),
    "roc_auc": roc_auc_score(
        y_test,
        prob,
    ),
}

print()

cm = confusion_matrix(
    y_test,
    pred,
)

print("\nConfusion Matrix\n")
print(cm)

for k, v in metrics.items():
    print(f"{k:<12}: {v:.4f}")

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    MODEL_DIR / "feature_importance.csv",
    index=False,
)

joblib.dump(
    model,
    MODEL_DIR / "random_forest.pkl",
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl",
)

joblib.dump(
    encoders,
    MODEL_DIR / "label_encoders.pkl",
)

joblib.dump(
    metrics,
    MODEL_DIR / "metrics.pkl",
)

joblib.dump(
    model.classes_,
    MODEL_DIR / "class_names.pkl",
)

joblib.dump(
    confusion_matrix(y_test, pred),
    MODEL_DIR / "confusion_matrix.pkl",
)

print()

print("Model Saved Successfully.")
