import numpy as np

def rms(x):
    return np.sqrt(np.mean(x**2))

def normalize(x):
    return x / np.max(np.abs(x))

