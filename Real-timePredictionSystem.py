import pickle
import joblib
import pandas as pd
import shap
import numpy as np

# -----------------------------
# Load trained model and preprocessing objects
# -----------------------------
model = joblib.load(r"D:\project\trained_model.pkl")
scaler = joblib.load(r"D:\project\scaler.pkl")
features = joblib.load(r"D:\project\features.pkl")

# Initialize SHAP explainer
explainer = shap.TreeExplainer(model)

# -----------------------------
# Real-time prediction function
# -----------------------------
def predict_fraud(transaction, model, scaler, features):
    # Convert transaction to DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Align features with training data
    transaction_engineered = transaction_df.reindex(columns=features, fill_value=0)

    # Scale features
    features_scaled = scaler.transform(transaction_engineered)

    # Predict
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    return prediction, probability, features_scaled

# -----------------------------
# Example transaction
# -----------------------------
new_transaction = {
    'step': 250,
    'type_encoded': 1,       # make sure categorical is encoded same as training
    'amount': 1500000,
    'hour': 12,
    'day_of_week': 2,
    'is_weekend': 0,
    'cust_mean_amount': 500000,
    'cust_std_amount': 200000,
    'cust_transaction_count': 5,
    'days_as_customer': 365,
    'amount_zscore': 3.0,
    'time_since_last_txn': 60
}

# -----------------------------
# Run prediction
# -----------------------------
is_fraud, probability, features_scaled = predict_fraud(new_transaction, model, scaler, features)
print(f"Fraud Prediction: {is_fraud}, Probability: {probability:.4f}")

# -----------------------------
# SHAP explanation for single transaction
# -----------------------------
shap_values_single = explainer.shap_values(features_scaled)

# Use force plot to visualize feature contribution
shap.force_plot(
    explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
    shap_values_single[0] if isinstance(shap_values_single, list) else shap_values_single,
    features_scaled,
    feature_names=features
)