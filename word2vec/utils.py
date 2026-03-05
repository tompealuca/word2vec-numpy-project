import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -15, 15)))


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
    )