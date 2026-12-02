
import numpy as np

def MSE(actual, predicted):
    """
    Mean Squared Error
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return np.mean((actual - predicted) ** 2)


def MAE(actual, predicted):
    """
    Mean Absolute Error
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return np.mean(np.abs(actual - predicted))


def QLIKE(actual, predicted):
    """
    Quasi-Likelihood loss for volatility forecasting.
    Both actual and predicted must be strictly positive.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if np.any(actual <= 0) or np.any(predicted <= 0):
        raise ValueError(
            "Actual and predicted volatility must be strictly positive."
        )

    return np.mean(actual / predicted - np.log(actual / predicted) - 1)
