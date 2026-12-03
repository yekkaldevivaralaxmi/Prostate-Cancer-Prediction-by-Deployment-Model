
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# 1. Load dataset
data = pd.read_csv("prostate_cancer_synthetic_dataset_1000.csv")

print("Dataset loaded successfully!")

# 2. Remove Patient_ID
data = data.drop(columns=["Patient_ID"])

# 3. Separate input and target
X = data.drop(columns=["Cancer"])
y = data["Cancer"]

# 4. Check class distribution
print("\nTarget distribution:")
print(y.value_counts())

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

# 7. Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 8. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 9. Evaluate model
print("\nMODEL PERFORMANCE")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

if y_test.nunique() == 2:
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. Save trained model
joblib.dump(model, "prostate_model.pkl")

print("\nModel saved successfully!")
print("File: prostate_model.pkl")
