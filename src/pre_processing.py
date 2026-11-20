import numpy as np
import scipy as sp

def pulse_isolation(x, y, threshold=0.3, beacon_frequency, sample_rate):
    pulse_start = []
    y_crop = []

    half_window = sample_rate / (2*beacon_frequency)

    x_norm = x / np.max(np.abs(x))
    indices = np.where(np.abs(x_norm) > threshold)[0]
    ref_start = indices[0]
    x_crop = x[ref_start - half_window : ref_start + half_window]

    for i in range(y.shape[0]):
        y_i = y[i]
        y_norm = y_i / np.max(np.abs(y_i))

        indices = np.where(np.abs(y_norm) > threshold)[0]

        t_start = indices[0]

        pulse_start.append([t_start])

    for i in range(y.shape[0]):
        global_start = np.min(pulse_start)
        y_crop.append(y[i][global_start - half_window : pulse_start[i] + half_window])
    
    return x_crop, y_crop