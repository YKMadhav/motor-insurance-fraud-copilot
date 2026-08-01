from backend.validator import validate
from backend.feature_builder import build_features
from backend.inference import predict_probability
from backend.fusion import weighted_fusion
from backend.risk_engine import (
    risk_category,
    premium_recommendation,
)


class InsuranceAgent:

    def __init__(self, fraud_model, car_model):

        self.fraud_model = fraud_model
        self.car_model = car_model

    def run(self, user_input):

        validate(user_input)

        fraud_features, car_features = build_features(
            user_input,
            self.fraud_model,
            self.car_model
        )

        fraud_result = predict_probability(
            self.fraud_model,
            fraud_features
        )

        car_result = predict_probability(
            self.car_model,
            car_features
        )

        score = weighted_fusion(
            fraud_result["probability"],
            car_result["probability"]
        )

        return {
            "fraud_probability": fraud_result["probability"],
            "car_probability": car_result["probability"],
            "risk_score": score,
            "risk_category": risk_category(score),
            "premium": premium_recommendation(score),
        }
