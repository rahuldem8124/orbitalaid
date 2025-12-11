import os
import joblib
from typing import Optional, Dict, Any
from sklearn.metrics import accuracy_score, f1_score, classification_report
from .data_loader import load_csv, prepare_features_labels, build_features

import plotly.graph_objects as go

MODEL_PATH = os.path.join("models", "satellite_model.pkl")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found. Train first via /train.")
    return joblib.load(MODEL_PATH)


def predict_on_csv(
    csv_path: str,
    label_column: Optional[str] = None,
    threshold_km: float = 50.0,
    limit_preview: int = 10,
    visualize: bool = True,
    save_html: Optional[str] = None
) -> Dict[str, Any]:
    """
    Predict collisions and optionally show 3D interactive visualization.
    """
    model = load_model()
    df = load_csv(csv_path)

    # If label exists, evaluate; else just predict
    has_label = label_column and label_column in df.columns
    if has_label:
        X, y = prepare_features_labels(df, label_column=label_column, threshold_km=threshold_km)
    else:
        X = build_features(df)
        y = None

    preds = model.predict(X)
    probas = model.predict_proba(X) if hasattr(model, "predict_proba") else None

    result = {
        "rows": int(len(df)),
        "preview": []
    }

    for i in range(min(limit_preview, len(df))):
        row = df.iloc[i]
        feat = X.iloc[i]

        preview_entry = {
            "index": int(i),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "z": float(row["z"]),
            "Vx": float(row["Vx"]),
            "Vy": float(row["Vy"]),
            "Vz": float(row["Vz"]),
            "pos_mag": float(feat.get("pos_mag", 0.0)),
            "vel_mag": float(feat.get("vel_mag", 0.0)),
            "distance_to_origin": float(
                (row["x"]**2 + row["y"]**2 + row["z"]**2) ** 0.5
            ),
            "pred_collision": int(preds[i])
        }

        if probas is not None:
            preview_entry["pred_proba"] = float(probas[i][1])

        result["preview"].append(preview_entry)

    if has_label:
        acc = float(accuracy_score(y, preds))
        f1 = float(f1_score(y, preds, zero_division=0))
        report = classification_report(y, preds, zero_division=0)
        result["metrics"] = {"accuracy": acc, "f1": f1, "report": report}

    # ========================
    # Visualization (Plotly 3D)
    # ========================
    if visualize:
        df_vis = df.copy()
        df_vis["prediction"] = preds

        safe = df_vis[df_vis["prediction"] == 0]
        risky = df_vis[df_vis["prediction"] == 1]

        fig = go.Figure()

        # Safe satellites (green)
        fig.add_trace(go.Scatter3d(
            x=safe["x"], y=safe["y"], z=safe["z"],
            mode="markers",
            marker=dict(size=3, color="green"),
            name="Safe"
        ))

        # Risky satellites (red)
        fig.add_trace(go.Scatter3d(
            x=risky["x"], y=risky["y"], z=risky["z"],
            mode="markers",
            marker=dict(size=4, color="red", symbol="diamond"),
            name="Collision Risk"
        ))

        fig.update_layout(
            title="🛰️ Satellite Collision Risk Prediction",
            scene=dict(
                xaxis_title="X (km)",
                yaxis_title="Y (km)",
                zaxis_title="Z (km)"
            ),
            legend=dict(x=0, y=1)
        )

        if save_html:
            fig.write_html(save_html)
            print(f"✅ Interactive visualization saved to {save_html}")
        else:
            fig.show()

    return result
