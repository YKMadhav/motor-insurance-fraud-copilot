from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def load_model(model_name):
    """
    Load all artifacts for a given model.
    """

    model_dir = MODELS_DIR / model_name

    return {
        "model": joblib.load(model_dir / "random_forest.pkl"),
        "features": joblib.load(model_dir / "feature_columns.pkl"),
        "encoders": joblib.load(model_dir / "label_encoders.pkl"),
    }


def load_models():
    fraud = load_model("fraud_oracle")
    car = load_model("car_insurance")

    return fraud, car
