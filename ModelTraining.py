import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns

# Load preprocessed/resampled data
data = joblib.load(r"D:\project\resampled_data.pkl")
X_train_resampled = data['X_train_resampled']
y_train_resampled = data['y_train_resampled']
X_test_scaled = data['X_test_scaled']
y_test = data['y_test']
features = data['features']

# Initialize LightGBM model
model = LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=30,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

# Train with early stopping
model.fit(
    X_train_resampled, y_train_resampled,
    eval_set=[(X_test_scaled, y_test)],
    eval_metric='auc',
    early_stopping_rounds=50,
    verbose=100
)

# Save model and scaler
joblib.dump(model, r"D:\project\trained_model.pkl")
joblib.dump(data['scaler'], r"D:\project\scaler.pkl")
joblib.dump(features, r"D:\project\features.pkl")

# Make predictions
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba > 0.3).astype(int)  # Adjust threshold if needed

# Evaluate
print("ROC-AUC Score:", roc_auc_score(y_test, y_pred_proba))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Fraud'],
            yticklabels=['Normal', 'Fraud'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
plt.figure(figsize=(10, 8))
plt.plot(recall, precision, marker='.')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()
