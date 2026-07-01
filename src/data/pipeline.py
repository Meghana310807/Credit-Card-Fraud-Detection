"""
Step 1 - Data pipeline.

Builds a leak-free three-way split and saves everything downstream steps need.

Fixes two bugs from the reference repo:
  (1) Scaler was fit on the FULL dataset before splitting -> leakage.
      Here: StandardScaler is fit ONLY on training-normal rows.
  (2) Test-normal rows overlapped with training rows.
      Here: every row lands in exactly ONE split (disjoint by construction).
Also fixes a third later: the fitted scaler is saved to data/scaler.pkl so
predict.py can preprocess genuinely new data the same way.

Split design (unsupervised anomaly detection):
  TRAIN: normal transactions only      -> learn the normal manifold
  VAL:   held-out normals + 1/2 frauds -> tune the decision threshold
  TEST:  held-out normals + 1/2 frauds -> final, untouched metrics
Frauds NEVER appear in TRAIN. The threshold is tuned on VAL only; TEST is
reported exactly once and never used to make any decision.
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SEED = 42
# We drop Time (it's a row index, not predictive) and keep V1..V28 + Amount.
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SPLITS_PATH = "data/splits.pkl"
SCALER_PATH = "data/scaler.pkl"


def build_splits(csv_path="data/creditcard.csv",
                 train_frac=0.6, val_frac=0.2, seed=SEED, save=True):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv_path)

    normal = df[df["Class"] == 0].reset_index(drop=True)
    fraud = df[df["Class"] == 1].reset_index(drop=True)

    # --- carve normals into disjoint train / val / test ---
    n_idx = rng.permutation(len(normal))
    n_train = int(train_frac * len(normal))
    n_val = int(val_frac * len(normal))
    train_n = normal.iloc[n_idx[:n_train]]
    val_n = normal.iloc[n_idx[n_train:n_train + n_val]]
    test_n = normal.iloc[n_idx[n_train + n_val:]]

    # --- split frauds 50/50 between val and test (none in train) ---
    f_idx = rng.permutation(len(fraud))
    half = len(fraud) // 2
    val_f = fraud.iloc[f_idx[:half]]
    test_f = fraud.iloc[f_idx[half:]]

    # --- assemble val/test (shuffled so labels aren't ordered) ---
    val = pd.concat([val_n, val_f]).sample(frac=1, random_state=seed)
    test = pd.concat([test_n, test_f]).sample(frac=1, random_state=seed)

    X_train = train_n[FEATURE_COLS].values
    X_val, y_val = val[FEATURE_COLS].values, val["Class"].values
    X_test, y_test = test[FEATURE_COLS].values, test["Class"].values

    # --- scaler fit on TRAIN NORMALS ONLY (this is the leak-free part) ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    splits = {
        "X_train": X_train.astype(np.float32),
        "X_val": X_val.astype(np.float32),
        "y_val": y_val.astype(np.int64),
        "X_test": X_test.astype(np.float32),
        "y_test": y_test.astype(np.int64),
        "feature_cols": FEATURE_COLS,
    }

    if save:
        os.makedirs("data", exist_ok=True)
        with open(SPLITS_PATH, "wb") as f:
            pickle.dump(splits, f)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)

    return splits, scaler


def _verify(splits):
    Xtr = splits["X_train"]
    Xv, yv = splits["X_val"], splits["y_val"]
    Xte, yte = splits["X_test"], splits["y_test"]
    print(f"X_train: {Xtr.shape}   (normals only)")
    print(f"X_val:   {Xv.shape}   frauds in val:  {int(yv.sum())}")
    print(f"X_test:  {Xte.shape}   frauds in test: {int(yte.sum())}")
    print()
    print(f"[A] train standardized  -> mean {Xtr.mean():+.4f}  std {Xtr.std():.4f}  (expect ~0, ~1)")
    print(f"[B] val/test NOT forced  -> val mean {Xv.mean():+.4f}  test mean {Xte.mean():+.4f}  (need NOT be 0)")
    print(f"[C] frauds placed: {int(yv.sum()) + int(yte.sum())}  (0 in train by construction)")


if __name__ == "__main__":
    splits, scaler = build_splits()
    _verify(splits)
    print(f"\nSaved -> {SPLITS_PATH}  and  {SCALER_PATH}")