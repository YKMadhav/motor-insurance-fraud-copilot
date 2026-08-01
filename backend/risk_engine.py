def risk_category(score):

    if score < 0.30:
        return "Low"

    elif score < 0.60:
        return "Medium"

    return "High"


def premium_recommendation(score):

    if score < 0.30:
        return "Standard Premium"

    elif score < 0.60:
        return "Increase Premium by 10%"

    return "Manual Investigation Required"
