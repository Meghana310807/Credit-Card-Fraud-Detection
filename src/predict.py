"""
Step 5 - Prediction / inference.

Loads the three saved artifacts and scores brand-new transactions:
    models/autoencoder.pth   - trained weights
    data/scaler.pkl          - the SAME scaler fit on training normals
    data/best_threshold.pkl  - decision cutoff tuned on validation

Why all three matter:
  - scaler: new data MUST be scaled with the training scaler, or reconstruction
    errors are on a different scale and the threshold becomes meaningless.
    (This is the third bug the reference repo had - it never saved the scaler.)
  - threshold: tuned once on validation, frozen, reused here. No peeking at
    labels at inference time.

Usage:
    python -m src.predict --input data/new_samples.csv
    python -m src.predict --input data/new_samples.csv --out results/predictions.csv

Input CSV must contain columns V1..V28 and Amount (a Class column, if present,
is ignored for scoring and only used to print accuracy if available).
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch

from src.models.autoencoder import Autoencoder

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
MODEL_PATH = "models/autoencoder.pth"
SCALER_PATH = "data/scaler.pkl"
THRESH_PATH = "data/best_threshold.pkl"


def load_artifacts():
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(THRESH_PATH, "rb") as f:
        threshold = float(pickle.load(f))
    model = Autoencoder(len(FEATURE_COLS))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, scaler, threshold


def score(df, model, scaler):
    """Return per-row reconstruction error (the anomaly score)."""
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    X = scaler.transform(df[FEATURE_COLS].values).astype("float32")
    with torch.no_grad():
        xt = torch.tensor(X)
        recon = model(xt)
        err = ((recon - xt) ** 2).mean(dim=1).numpy()
    return err


def predict(input_csv, out_csv=None):
    model, scaler, threshold = load_artifacts()
    df = pd.read_csv(input_csv)

    err = score(df, model, scaler)
    flag = (err > threshold).astype(int)

    out = df.copy()
    out["recon_error"] = err
    out["is_fraud_pred"] = flag

    print(f"threshold = {threshold:.4f}\n")
    cols = ["recon_error", "is_fraud_pred"]
    if "Class" in df.columns:
        cols = ["Class"] + cols
    print(out[cols].to_string(
        index=True,
        formatters={"recon_error": lambda v: f"{v:.4f}"}))

    n_flagged = int(flag.sum())
    print(f"\nflagged {n_flagged} / {len(df)} as fraud")

    if "Class" in df.columns:
        correct = int((flag == df["Class"].values).sum())
        print(f"matches true label on {correct}/{len(df)} rows "
              f"(note: tiny sample, not a real metric)")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        out.to_csv(out_csv, index=False)
        print(f"\nwrote {out_csv}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with V1..V28, Amount")
    ap.add_argument("--out", default=None, help="optional output CSV path")
    args = ap.parse_args()
    predict(args.input, args.out)