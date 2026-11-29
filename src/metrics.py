import numpy as np


def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / np.abs(y).sum()


def bias(y, yhat):
    return np.asarray(yhat, float).sum() / np.asarray(y, float).sum() - 1