import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
import os

# Page config
st.set_page_config(page_title="Fraud Alert Dashboard", layout="wide", page_icon="🚨")

@st.cache_resource
def load_models():
    scaler = joblib.load("models/scaler.pkl")
    iso_forest = joblib.load("models/isolation_forest.pkl")
    ae = tf.keras.models.load_model("models/autoencoder.keras")
    ae_threshold = np.load("models/ae_threshold.npy")
    return scaler, iso_forest, ae, ae_threshold

def get_anomaly_scores(df, scaler, iso_forest, ae, ae_threshold):
    features = ['Amount', 'Hour', 'Merchant_Code', 'Distance']
    X = scaler.transform(df[features])
    
    # Isolation Forest Scores (lower = more anomalous)
    iso_scores = iso_forest.decision_function(X)
    
    # AutoEncoder Reconstruction Error
    ae_preds = ae.predict(X, verbose=0)
    ae_scores = np.mean(np.power(X - ae_preds, 2), axis=1)
    
    # Combined Risk Score (Normalized)
    # Invert IF score so higher = more anomalous
    iso_norm = (iso_scores.max() - iso_scores) / (iso_scores.max() - iso_scores.min() + 1e-8)
    ae_norm = (ae_scores - ae_scores.min()) / (ae_scores.max() - ae_scores.min() + 1e-8)
    
    risk_score = (iso_norm * 0.4) + (ae_norm * 0.6)
    return risk_score, ae_scores

def main():
    st.title("🚨 Financial Fraud Detection & Alert System")
    st.markdown("---")
    
    scaler, iso_forest, ae, ae_threshold = load_models()
    
    # Sidebar for controls
    st.sidebar.header("⚙️ Controls")
    data_source = st.sidebar.radio("Data Source", ["Use Synthetic Data", "Upload CSV"])
    
    if data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload Transactions CSV", type=["csv"])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
        else:
            st.info("Please upload a CSV file to begin.")
            return
    else:
        if os.path.exists("data/transactions.csv"):
            df = pd.read_csv("data/transactions.csv").sample(1000) # Sample for dashboard performance
        else:
            st.error("Synthetic data not found. Run `python src/generate_data.py` first.")
            return

    # Process Data
    with st.spinner("Analyzing transactions..."):
        risk_scores, ae_errors = get_anomaly_scores(df, scaler, iso_forest, ae, ae_threshold)
        df['Risk_Score'] = risk_scores
        df['AE_Error'] = ae_errors
        
    # Alert Threshold
    threshold = st.sidebar.slider("Alert Sensitivity (Risk Score Threshold)", 0.0, 1.0, 0.65, 0.01)
    
    # Filter Alerts
    alerts_df = df[df['Risk_Score'] >= threshold].sort_values(by='Risk_Score', ascending=False)
    
    # --- DASHBOARD LAYOUT ---
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{len(df):,}")
    col2.metric("🚨 Fraud Alerts", f"{len(alerts_df):,}", delta=f"{len(alerts_df)/len(df)*100:.2f}%")
    col3.metric("Avg Risk Score", f"{df['Risk_Score'].mean():.3f}")
    col4.metric("Max Risk Score", f"{df['Risk_Score'].max():.3f}")
    
    st.markdown("---")
    
    # Main Content Tabs
    tab1, tab2, tab3 = st.tabs(["🚨 Live Alerts", "📊 Analytics", "🔍 Transaction Details"])
    
    with tab1:
        st.subheader("High-Risk Transaction Alerts")
        if len(alerts_df) > 0:
            # Highlight high risk
            def highlight_risk(s):
                return ['background-color: rgba(255,0,0,0.2)' if v > 0.8 else 
                        'background-color: rgba(255,165,0,0.2)' if v > 0.6 else '' for v in s]
            
            st.dataframe(
                alerts_df.style.apply(highlight_risk, subset=['Risk_Score']),
                use_container_width=True,
                height=400
            )
        else:
            st.success("✅ No high-risk alerts at the current sensitivity level.")
            
    with tab2:
        st.subheader("Risk Distribution & Analytics")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_hist = px.histogram(df, x="Risk_Score", nbins=50, color_discrete_sequence=['#1f77b4'],
                                    title="Distribution of Risk Scores")
            fig_hist.add_vline(x=threshold, line_dash="dash", line_color="red", 
                               annotation_text="Alert Threshold")
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col2:
            fig_scatter = px.scatter(df, x="Amount", y="Hour", color="Risk_Score",
                                     color_continuous_scale='Reds', title="Amount vs. Time (Color = Risk)")
            st.plotly_chart(fig_scatter, use_container_width=True)
            
    with tab3:
        st.subheader("Deep Dive: AutoEncoder Reconstruction Error")
        st.markdown("""
        The AutoEncoder was trained *only* on normal transactions. 
        High reconstruction errors indicate the model has never seen this pattern before (Anomaly).
        """)
        fig_ae = px.scatter(df, x="Risk_Score", y="AE_Error", color="Risk_Score",
                            color_continuous_scale='Viridis', title="Risk Score vs AE Reconstruction Error")
        st.plotly_chart(fig_ae, use_container_width=True)

if __name__ == "__main__":
    main()