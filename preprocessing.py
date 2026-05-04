import numpy as np

def preprocess_input(data: dict):
    """
    Convert input into model-ready format
    Feature order MUST match training
    """

    feature_order = [
        "Height_cm",
        "Weight_g",
        "Wing_Length_cm",
        "Beak_Size_cm"
    ]

    processed = [data[feature] for feature in feature_order]

    return np.array(processed).reshape(1, -1)