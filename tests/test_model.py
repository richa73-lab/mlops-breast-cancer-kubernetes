import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer


def test_model_loads_and_predicts():
    model = joblib.load("models/breast_cancer_model.pkl")

    data = load_breast_cancer()
    sample = data.data[:1]

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]

    print(f"Model prediction: {prediction[0]}")