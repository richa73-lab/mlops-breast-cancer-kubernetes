import mlflow
import mlflow.sklearn
import joblib
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# -----------------------------
# 1. Load Dataset
# -----------------------------
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset loaded successfully")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])


# -----------------------------
# 2. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------
# 3. MLflow Experiment
# -----------------------------
mlflow.set_experiment("Breast Cancer Classification")


# -----------------------------
# 4. Start MLflow Run
# -----------------------------
with mlflow.start_run():

    # Model parameters
    n_estimators = 50
    max_depth = 5

    # -----------------------------
    # 5. Create Model
    # -----------------------------
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    # -----------------------------
    # 6. Train Model
    # -----------------------------
    model.fit(X_train, y_train)
    # Save trained model
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/breast_cancer_model.pkl")

    print("Model saved to models/breast_cancer_model.pkl")

    # -----------------------------
    # 7. Prediction
    # -----------------------------
    y_pred = model.predict(X_test)

    # -----------------------------
    # 8. Calculate Metrics
    # -----------------------------
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\nModel Results")
    print("-------------------")
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

    # -----------------------------
    # 9. Log Parameters
    # -----------------------------
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    # -----------------------------
    # 10. Log Metrics
    # -----------------------------
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # -----------------------------
    # 11. Log Model
    # -----------------------------
    mlflow.sklearn.log_model(
        model,
        "model"
    )

    print("\nExperiment logged successfully!")