import numpy as np

def manhattan(v1, v2):
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    return np.sum(np.abs(v1 - v2))

def euclidienne(v1, v2):
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    return np.sqrt(np.sum((v1 - v2)**2))

def chebychev(v1, v2):
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    return np.max(np.abs(v1 - v2))

def canberra(v1, v2):
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    return np.sum(np.abs(v1 - v2) / (np.abs(v1) + np.abs(v2) + 1e-10))
