import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional

REQUIRED_CORE = ["x", "y", "z", "Vx", "Vy", "Vz"]

def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV loaded but contains no rows: {path}")
    # Normalize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]

    # 🔄 Copy simulation columns into core names, but keep originals too
    col_map = {
        "x_sim": "x",
        "y_sim": "y",
        "z_sim": "z",
        "Vx_sim": "Vx",
        "Vy_sim": "Vy",
        "Vz_sim": "Vz",
    }
    for sim_col, core_col in col_map.items():
        if sim_col in df.columns and core_col not in df.columns:
            df[core_col] = df[sim_col]

    return df

def ensure_columns(df: pd.DataFrame, cols) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. "
                         f"Available: {list(df.columns)}")

def make_labels_by_distance(
    df: pd.DataFrame,
    threshold_km: float = 50.0,
    label_column: Optional[str] = None
) -> pd.Series:
    """
    If label_column exists, use it as labels (coerced to int).
    Otherwise derive a 'close approach' label:
      - If *_sim exist: distance between (x,y,z) and (x_sim,y_sim,z_sim)
      - Else: radial distance to origin
    """
    if label_column and label_column in df.columns:
        return df[label_column].astype(int)

    ensure_columns(df, ["x", "y", "z"])

    if {"x_sim", "y_sim", "z_sim"}.issubset(df.columns):
        dx = df["x"].astype(float) - df["x_sim"].astype(float)
        dy = df["y"].astype(float) - df["y_sim"].astype(float)
        dz = df["z"].astype(float) - df["z_sim"].astype(float)
        dist = np.sqrt(dx*dx + dy*dy + dz*dz)
    else:
        dist = np.sqrt(
            df["x"].astype(float)**2 +
            df["y"].astype(float)**2 +
            df["z"].astype(float)**2
        )
    return (dist < float(threshold_km)).astype(int)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    ensure_columns(df, REQUIRED_CORE)
    feats = pd.DataFrame(index=df.index)

    # Core features
    for c in REQUIRED_CORE:
        feats[c] = df[c].astype(float)

    # Magnitudes
    feats["pos_mag"] = np.sqrt(feats["x"]**2 + feats["y"]**2 + feats["z"]**2)
    feats["vel_mag"] = np.sqrt(feats["Vx"]**2 + feats["Vy"]**2 + feats["Vz"]**2)

    # Cross terms
    feats["xVy"] = feats["x"] * feats["Vy"]
    feats["yVz"] = feats["y"] * feats["Vz"]
    feats["zVx"] = feats["z"] * feats["Vx"]

    return feats

def prepare_features_labels(
    df: pd.DataFrame,
    label_column: Optional[str] = None,
    threshold_km: float = 50.0
) -> Tuple[pd.DataFrame, pd.Series]:
    X = build_features(df)
    y = make_labels_by_distance(df, threshold_km=threshold_km, label_column=label_column)
    return X, y
