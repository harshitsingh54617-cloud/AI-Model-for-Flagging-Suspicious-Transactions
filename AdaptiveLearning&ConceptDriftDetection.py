import numpy as np
import matplotlib.pyplot as plt
from river import drift
from sklearn.linear_model import SGDClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import joblib

# -----------------------------
# Custom wrapper so pipeline supports partial_fit
# -----------------------------
class OnlinePipeline(Pipeline):
    def __init__(self, steps, classes):
        super().__init__(steps)
        self.initialized = False
        self.classes = classes
        # compute global class weights once
        self.class_weights = compute_class_weight(
            class_weight="balanced",
            classes=self.classes,
            y=y_test  # <-- global label distribution
        )
        self.class_weight_dict = {cls: w for cls, w in zip(self.classes, self.class_weights)}

    def partial_fit(self, X, y=None, classes=None):
        # On first call, fit transformers
        if not self.initialized:
            for name, transform in self.steps[:-1]:
                X = transform.fit_transform(X, y)
            self.initialized = True
        else:
            # Only transform afterwards
            for name, transform in self.steps[:-1]:
                X = transform.transform(X)

        # Last step is estimator
        est = self.steps[-1][1]

        # Balanced sample weights using precomputed global weights
        sample_weight = np.array([self.class_weight_dict[cls] for cls in y])
        est.partial_fit(X, y, classes=self.classes, sample_weight=sample_weight)
        return self

# -----------------------------
# Load preprocessed data
# -----------------------------
data = joblib.load(r"D:\project\resampled_data.pkl")
X_test_scaled = data['X_test_scaled']
y_test = data['y_test'].values  # ensure NumPy array

# -----------------------------
# Initialize drift detector & online pipeline
# -----------------------------
classes = np.unique(y_test)  # global list of all possible classes
drift_detector = drift.ADWIN()

online_model = OnlinePipeline([
    ("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
    ("scaler", StandardScaler(with_mean=False)),
    ("clf", SGDClassifier(loss="log_loss", random_state=42))
], classes=classes)

# -----------------------------
# Function to monitor concept drift
# -----------------------------
def monitor_concept_drift(X_stream, y_stream, model, drift_detector, batch_size=1000):
    drifts = []
    accuracies = []

    for i in range(0, len(X_stream), batch_size):
        X_batch = X_stream[i:i+batch_size]
        y_batch = y_stream[i:i+batch_size]

        if i == 0:
            model.partial_fit(X_batch, y_batch)  # initialize
            accuracy = 1.0
        else:
            predictions = model.predict(X_batch)
            accuracy = np.mean(predictions == y_batch)
            accuracies.append(accuracy)

            # Drift detection
            drift_detector.update(accuracy)
            if drift_detector.drift_detected:
                drifts.append(i)
                print(f"⚠️ Concept drift detected at batch {i}")

            # Update model with new data
            model.partial_fit(X_batch, y_batch)

    return drifts, accuracies

# -----------------------------
# Run concept drift monitoring
# -----------------------------
drifts, accuracies = monitor_concept_drift(
    X_test_scaled,
    y_test,
    online_model,
    drift_detector,
    batch_size=500
)

# -----------------------------
# Plot accuracy and detected drift points
# -----------------------------
plt.figure(figsize=(12, 6))
plt.plot(accuracies, label='Accuracy')
for drift_point in drifts:
    plt.axvline(x=drift_point//500, color='red', linestyle='--',
                label='Drift detected' if drift_point == drifts[0] else "")
plt.title('Model Accuracy Over Time with Concept Drift Detection')
plt.xlabel('Batch Number')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()
