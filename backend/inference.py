import numpy as np


def predict_probability(model_bundle, X):

    model = model_bundle["model"]

    probability = model.predict_proba(X)[0][1]

    prediction = model.predict(X)[0]

    return {
        "prediction": int(prediction),
        "probability": float(probability)
    }
