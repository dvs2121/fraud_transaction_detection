import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, average_precision_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

def load_and_preprocess():
    df = pd.read_csv("data/transactions.csv")
    features = ['Amount', 'Hour', 'Merchant_Code', 'Distance']
    X = df[features]
    y = df['Is_Fraud']
    
    # RobustScaler is less sensitive to outliers than StandardScaler
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    joblib.dump(scaler, "models/scaler.pkl")
    return X_train, X_test, y_train, y_test

def train_isolation_forest(X_train, X_test, y_test):
    print("🌲 Training Isolation Forest...")
    # contamination is set slightly above the actual fraud ratio to catch edge cases
    iso_forest = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    iso_forest.fit(X_train)
    
    # Predictions: -1 for anomaly, 1 for normal
    preds = iso_forest.predict(X_test)
    preds_binary = np.where(preds == -1, 1, 0)
    
    print("Isolation Forest Report:")
    print(classification_report(y_test, preds_binary, target_names=['Normal', 'Fraud']))
    joblib.dump(iso_forest, "models/isolation_forest.pkl")

def build_autoencoder(input_dim):
    input_layer = layers.Input(shape=(input_dim,))
    
    # Encoder
    encoded = layers.Dense(64, activation='relu')(input_layer)
    encoded = layers.Dense(32, activation='relu')(encoded)
    encoded = layers.Dense(16, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(32, activation='relu')(encoded)
    decoded = layers.Dense(64, activation='relu')(decoded)
    decoded = layers.Dense(input_dim, activation='linear')(decoded)
    
    autoencoder = models.Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder

def train_autoencoder(X_train, X_test, y_train, y_test):
    print("🧠 Training AutoEncoder (Semi-Supervised)...")
    
    # CRITICAL FOR CLASS IMBALANCE: Train ONLY on normal transactions
    X_train_normal = X_train[y_train == 0]
    print(f"Training AutoEncoder on {len(X_train_normal)} normal transactions.")
    
    input_dim = X_train.shape[1]
    autoencoder = build_autoencoder(input_dim)
    
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    autoencoder.fit(
        X_train_normal, X_train_normal,
        epochs=50,
        batch_size=256,
        shuffle=True,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Calculate reconstruction errors on test set
    preds = autoencoder.predict(X_test)
    mse = np.mean(np.power(X_test - preds, 2), axis=1)
    
    # Threshold tuning: Use the 99th percentile of normal validation errors as threshold
    val_preds = autoencoder.predict(X_train[y_train == 0][:1000])
    val_mse = np.mean(np.power(X_train[y_train == 0][:1000] - val_preds, 2), axis=1)
    threshold = np.percentile(val_mse, 99)
    
    print(f"AutoEncoder Threshold (99th percentile): {threshold:.4f}")
    
    # Evaluate
    y_pred_ae = (mse > threshold).astype(int)
    print("AutoEncoder Report:")
    print(classification_report(y_test, y_pred_ae, target_names=['Normal', 'Fraud']))
    print(f"PR-AUC: {average_precision_score(y_test, mse):.4f}")
    
    autoencoder.save("models/autoencoder.keras")
    np.save("models/ae_threshold.npy", threshold)

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_preprocess()
    train_isolation_forest(X_train, X_test, y_test)
    train_autoencoder(X_train, X_test, y_train, y_test)
    print("✅ All models trained and saved to /models")