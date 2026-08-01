FRAUD_WEIGHT = 0.70
CAR_WEIGHT = 0.30


def weighted_fusion(fraud_prob, car_prob):

    score = (
        FRAUD_WEIGHT * fraud_prob +
        CAR_WEIGHT * car_prob
    )

    return score
