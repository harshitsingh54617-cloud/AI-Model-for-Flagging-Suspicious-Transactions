import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------
# Load model and scaler
# -----------------------------
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load(r"D:\project\trained_model.pkl")
    scaler = joblib.load(r"D:\project\scaler.pkl")
    features = joblib.load(r"D:\project\features.pkl")
    return model, scaler, features

model, scaler, features = load_model_and_scaler()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("⚙️ Options")
option = st.sidebar.radio("Choose Action:", ["Upload File", "Manual Entry"])

# -----------------------------
# Upload CSV
# -----------------------------
if option == "Upload File":
    st.subheader("📂 Upload Transactions CSV")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            st.write("✅ File uploaded successfully!")
            st.dataframe(df.head())

            # Ensure correct features
            missing_cols = [col for col in features if col not in df.columns]
            if missing_cols:
                st.error(f"❌ Missing required columns: {missing_cols}")
            else:
                # Scale features
                X_scaled = scaler.transform(df[features])

                # Predict
                y_pred_proba = model.predict_proba(X_scaled)[:, 1]
                y_pred = (y_pred_proba > 0.3).astype(int)

                df["Fraud Probability"] = y_pred_proba
                df["Fraud Prediction"] = y_pred

                st.success("✅ Predictions complete!")
                st.dataframe(df.head())

                # Plot Fraud Probability Distribution
                st.subheader("📊 Fraud Probability Distribution")
                plt.figure(figsize=(10, 6))
                sns.histplot(df["Fraud Probability"], bins=50, kde=True, color="blue")
                plt.title("Fraud Probability Distribution")
                st.pyplot(plt)

        except Exception as e:
            st.error(f"Error reading file: {e}")

# -----------------------------
# Manual Entry
# -----------------------------
elif option == "Manual Entry":
    st.subheader("📝 Enter Transaction Details")

    input_data = {}
    for feature in features:
        input_data[feature] = st.number_input(f"Enter {feature}", value=0.0)

    if st.button("Predict"):
        df_input = pd.DataFrame([input_data])
        X_scaled = scaler.transform(df_input)
        y_pred_proba = model.predict_proba(X_scaled)[:, 1][0]
        y_pred = int(y_pred_proba > 0.3)

        st.write(f"🔮 Fraud Probability: **{y_pred_proba:.2f}**")
        st.write(f"🛡️ Prediction: {'Fraud' if y_pred == 1 else 'Normal'}")
