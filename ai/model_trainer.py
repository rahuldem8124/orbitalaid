import os
import joblib
from typing import Optional, Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from .data_loader import load_csv, prepare_features_labels

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "satellite_model.pkl")

def train_model(
    train_csv_path: str,
    label_column: Optional[str] = None,
    threshold_km: float = 50.0,
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Any]:
    df = load_csv(train_csv_path)
    X, y = prepare_features_labels(df, label_column=label_column, threshold_km=threshold_km)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "report": classification_report(y_val, y_pred, zero_division=0)
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return {"model_path": MODEL_PATH, "metrics": metrics}
