import joblib
import shap
import matplotlib.pyplot as plt

# -----------------------------
# Load trained model and preprocessed data
# -----------------------------
model = joblib.load(r"D:\project\trained_model.pkl")

# Load dictionary data
data = joblib.load(r"D:\project\resampled_data.pkl")
X_test_scaled = data['X_test_scaled']        # scaled test set
y_test = data['y_test']                      # test labels
features = data['features']                  # feature names

# -----------------------------
# Initialize SHAP TreeExplainer
# -----------------------------
explainer = shap.TreeExplainer(model)

# Compute SHAP values for the test set
shap_values = explainer.shap_values(X_test_scaled)

# -----------------------------
# SHAP summary plot (all features)
# -----------------------------
shap.summary_plot(shap_values, X_test_scaled, feature_names=features, show=True)

# -----------------------------
# SHAP feature importance (bar plot)
# -----------------------------
plt.figure(figsize=(12, 8))
# For LightGBM binary classifier, shap_values is a list [class0, class1]
shap.summary_plot(shap_values[1], X_test_scaled, feature_names=features, plot_type='bar')
plt.title('Feature Importance for Fraud Detection')
plt.tight_layout()
plt.show()

# -----------------------------
# Detailed SHAP summary plot
# -----------------------------
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values[1], X_test_scaled, feature_names=features)
plt.title('SHAP Summary Plot - Impact on Fraud Detection')
plt.tight_layout()
plt.show()
