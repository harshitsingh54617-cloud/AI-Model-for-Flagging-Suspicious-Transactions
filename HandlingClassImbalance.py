import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import joblib

# -----------------------------
# Load engineered dataset
# -----------------------------
df_engineered = pd.read_csv(r"D:\project\engineered_data.csv")

# -----------------------------
# Select features and target
# -----------------------------
features = ['amount', 'hour', 'day_of_week', 'is_weekend', 'cust_mean_amount', 
            'cust_std_amount', 'cust_transaction_count', 'days_as_customer',
            'amount_zscore', 'time_since_last_txn', 'type_encoded']

X = df_engineered[features]
y = df_engineered['isFraud']

# -----------------------------
# Time-based train/test split
# -----------------------------
X_sorted = X.iloc[df_engineered['step'].argsort()]
y_sorted = y.iloc[df_engineered['step'].argsort()]

split_idx = int(0.8 * len(X_sorted))
X_train, X_test = X_sorted[:split_idx], X_sorted[split_idx:]
y_train, y_test = y_sorted[:split_idx], y_sorted[split_idx:]

# -----------------------------
# Scale features
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Handle class imbalance with pipeline
# -----------------------------
resampling_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),  # Fill NaNs first
    ('oversample', SMOTE(sampling_strategy=0.1, random_state=42)),  # Oversample minority
    ('undersample', RandomUnderSampler(sampling_strategy=0.5, random_state=42))  # Undersample majority
])

X_train_resampled, y_train_resampled = resampling_pipeline.fit_resample(X_train_scaled, y_train)

# -----------------------------
# Save processed/resampled data
# -----------------------------
joblib.dump({
    'X_train_resampled': X_train_resampled,
    'y_train_resampled': y_train_resampled,
    'X_test_scaled': X_test_scaled,
    'y_test': y_test,
    'scaler': scaler,
    'features': features
}, "resampled_data.pkl")

print("✅ Data preprocessing, resampling, and saving complete!")
