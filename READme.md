# Fraud Detection in Financial Transactions

An end-to-end machine learning pipeline for detecting fraudulent financial transactions using Anomaly Detection techniques. 

## 🎯 Goals
- Identify suspicious transactions using **Isolation Forest** and **AutoEncoders**.
- Address severe **class imbalance** (fraud is typically < 0.2% of transactions).
- Provide a real-time, **alert-based dashboard** for risk analysts.

## 🏗️ Architecture
1. **Data Ingestion**: Uses synthetic anonymized data (or upload your own CSV).
2. **Preprocessing**: Robust scaling, handling of missing values.
3. **Modeling**:
   - *Isolation Forest*: Unsupervised tree-based anomaly detection.
   - *AutoEncoder (Neural Network)*: Semi-supervised reconstruction error-based detection (trained only on normal data).
4. **Dashboard**: Streamlit app for real-time monitoring and alert generation.

