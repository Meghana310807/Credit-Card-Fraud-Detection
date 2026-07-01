"""
Step 0 - Synthetic data generator.

Mirrors the Kaggle Credit Card Fraud schema exactly:
    columns = [Time, V1..V28, Amount, Class]   Class: 0 = normal, 1 = fraud

Why synthetic: the real creditcard.csv needs a Kaggle login. This lets the full
pipeline run end-to-end now. To use REAL data: download creditcard.csv, put it in
data/, and nothing downstream changes.

HONESTY NOTE: metrics on synthetic data only prove the pipeline is correct.
They are NOT representative of real-world fraud-detection performance.
"""
import numpy as np
import pandas as pd

N_NORMAL = 50_000
N_FRAUD = 150
N_V = 28          # V1..V28
SEED = 42


def generate(n_normal=N_NORMAL, n_fraud=N_FRAUD, seed=SEED):
    rng = np.random.default_rng(seed)

    # Normal: the "normal manifold" the autoencoder will learn to reconstruct.
    normal_V = rng.normal(0.0, 1.0, size=(n_normal, N_V))

    # Fraud: shifted + heavier-tailed so it sits OFF the normal manifold.
    # This off-manifold gap is what reconstruction error will later detect.
    shift = rng.normal(0.0, 1.0, size=N_V) * 2.5
    fraud_V = rng.normal(0.0, 1.0, size=(n_fraud, N_V)) * 1.8 + shift

    # Amount: log-normal; frauds skew slightly larger on average.
    normal_amount = rng.lognormal(3.0, 1.0, size=n_normal)
    fraud_amount = rng.lognormal(3.6, 1.1, size=n_fraud)

    n_total = n_normal + n_fraud
    V = np.vstack([normal_V, fraud_V])
    amount = np.concatenate([normal_amount, fraud_amount])
    label = np.concatenate([np.zeros(n_normal, int), np.ones(n_fraud, int)])

    # Shuffle so fraud isn't all at the bottom, then assign monotonic Time.
    order = rng.permutation(n_total)
    V, amount, label = V[order], amount[order], label[order]
    time = np.sort(rng.uniform(0, 172_792, size=n_total))

    cols = {"Time": time}
    for i in range(N_V):
        cols[f"V{i+1}"] = V[:, i]
    cols["Amount"] = amount
    cols["Class"] = label
    return pd.DataFrame(cols)


if __name__ == "__main__":
    df = generate()
    out = "data/creditcard.csv"
    df.to_csv(out, index=False)
    n_fraud = int(df["Class"].sum())
    print(f"Wrote {out}")
    print(f"  rows : {len(df):,}")
    print(f"  cols : {df.shape[1]}  ({list(df.columns[:3])} ... {list(df.columns[-2:])})")
    print(f"  fraud: {n_fraud}  ({100*n_fraud/len(df):.3f}%)")