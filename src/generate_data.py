import pandas as pd
import numpy as np
import os

def generate_synthetic_data(n_samples=100000, fraud_ratio=0.005, save_path="data/transactions.csv"):
    """Generates anonymized transaction data with severe class imbalance."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    np.random.seed(42)
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    # Normal transactions (Clustered around typical spending)
    normal_data = np.random.normal(loc=[50, 12, 100, 1], scale=[30, 5, 50, 0.5], size=(n_normal, 4))
    
    # Fraud transactions (Anomalous patterns: high amount, unusual time, etc.)
    fraud_data = np.random.normal(loc=[200, 3, 800, 5], scale=[100, 2, 300, 2], size=(n_fraud, 4))
    
    # Features: [Amount, Hour_of_Day, Merchant_Category_Code, Distance_from_Home]
    X = np.vstack([normal_data, fraud_data])
    y = np.hstack([np.zeros(n_normal), np.ones(n_fraud)])
    
    # Shuffle
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    df = pd.DataFrame(X, columns=['Amount', 'Hour', 'Merchant_Code', 'Distance'])
    df['Is_Fraud'] = y.astype(int)
    
    # Add transaction ID and Timestamp
    df['Transaction_ID'] = [f"TXN_{i:07d}" for i in range(n_samples)]
    df['Timestamp'] = pd.date_range(start="2026-01-01", periods=n_samples, freq="T")
    
    df.to_csv(save_path, index=False)
    print(f"✅ Generated {n_samples} transactions ({n_fraud} frauds) saved to {save_path}")

if __name__ == "__main__":
    generate_synthetic_data()