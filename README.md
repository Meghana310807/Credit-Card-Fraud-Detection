# Credit Card Fraud Detection using Deep Autoencoders

An unsupervised anomaly detection system for identifying fraudulent
credit card transactions using a **PyTorch Autoencoder**. The model is
trained exclusively on legitimate transactions to learn normal spending
patterns and detect fraudulent transactions based on reconstruction
error.

------------------------------------------------------------------------

# Overview

Credit card fraud detection is a highly imbalanced classification
problem where fraudulent transactions constitute only a small fraction
of all transactions. Instead of relying on supervised learning, this
project uses an **Autoencoder**, an unsupervised deep learning model, to
learn the distribution of normal transactions. Transactions with high
reconstruction error are flagged as anomalies and classified as
potential fraud.

------------------------------------------------------------------------

# Features

-   Unsupervised fraud detection using Deep Autoencoders
-   Trained only on legitimate transactions
-   Automatic anomaly detection using reconstruction error
-   Threshold optimization for fraud classification
-   Modular PyTorch training and evaluation pipeline
-   Separate inference pipeline for predicting new transactions
-   Performance evaluation using multiple classification metrics

------------------------------------------------------------------------

# Dataset

**Dataset:** Credit Card Fraud Detection Dataset (Kaggle)

-   Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
-   Total transactions: **284,807**
-   Fraudulent transactions: **492**
-   Features:
    -   28 PCA-transformed features (V1--V28)
    -   Time
    -   Amount
    -   Class (0 = Normal, 1 = Fraud)

The dataset is highly imbalanced, making it well suited for anomaly
detection techniques.

------------------------------------------------------------------------

# Project Structure

``` text
Credit-Card-Fraud-Detection/
│
├── data/
│   └── creditcard.csv
├── models/
│   └── autoencoder.pth
├── notebooks/
│   └── training.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── utils.py
├── requirements.txt
├── README.md
└── LICENSE
```

------------------------------------------------------------------------

# Model Architecture

The project uses a fully connected Autoencoder consisting of:

**Encoder** - Input Layer - Hidden Layers - Latent Representation

**Decoder** - Hidden Layers - Output Layer

The objective is to minimize reconstruction loss for legitimate
transactions.

During inference, transactions producing reconstruction errors above the
optimized threshold are classified as fraudulent.

------------------------------------------------------------------------

# Workflow

``` text
Credit Card Transactions
          │
          ▼
 Data Preprocessing
          │
          ▼
 Train Autoencoder
 (Normal Transactions)
          │
          ▼
 Reconstruction Error
          │
          ▼
 Threshold Optimization
          │
          ▼
 Fraud / Normal Prediction
```

------------------------------------------------------------------------

# Installation

``` bash
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
```

------------------------------------------------------------------------

# Usage

## Train the model

``` bash
python src/train.py
```

## Evaluate the model

``` bash
python src/evaluate.py
```

## Run inference

``` bash
python src/inference.py
```

------------------------------------------------------------------------

# Results

  Metric      Score
  ----------- -----------
  ROC-AUC     **0.960**
  Precision   **68.5%**
  Recall      **66.3%**
  F1-Score    **67.4%**

These results demonstrate that the Autoencoder effectively distinguishes
anomalous transactions despite the severe class imbalance.

------------------------------------------------------------------------

# Technologies Used

-   Python
-   PyTorch
-   NumPy
-   Pandas
-   Scikit-learn
-   Matplotlib
-   Jupyter Notebook

------------------------------------------------------------------------

# Future Improvements

-   Experiment with Variational Autoencoders (VAE)
-   Hyperparameter optimization
-   Deploy as a Flask/FastAPI web service
-   Real-time fraud detection using streaming data
-   Compare against Isolation Forest and One-Class SVM
-   Add model explainability using SHAP or reconstruction error analysis

------------------------------------------------------------------------

# Key Learnings

-   Unsupervised anomaly detection with Autoencoders
-   Handling highly imbalanced datasets
-   PyTorch model development and training
-   Threshold selection using reconstruction error
-   Evaluation using ROC-AUC, Precision, Recall, and F1-score
-   Building modular deep learning pipelines for training and inference

------------------------------------------------------------------------

# License

This project is intended for educational and research purposes.
