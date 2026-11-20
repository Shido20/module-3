import numpy as np
import scipy as sp

def pulse_detection(y, threshold=0.3, window=100):
    y_norm = y / np.max(np.abs(y))

    envelope = np.sqrt(
        np.convolve(y_norm**2, np.ones(window) / window, mode="same")
    )

    indices = np.where(envelope > threshold)[0]

    return indices[0]

def pulse_isolation(x, y, threshold, beacon_frequency, sample_rate):
    pulse_start = []
    y_crop = []

    half_window = int(sample_rate / (10*beacon_frequency))

    x_norm = x / np.max(np.abs(x))
    indices = np.where(np.abs(x_norm) > threshold)[0]
    ref_start = indices[0]
    x_crop = x[
        max(0, ref_start - half_window): 
        ref_start + half_window
    ]

    for i in range(y.shape[0]):
        y_i = y[i]
        t_start = pulse_detection(y_i)
        pulse_start.append(t_start)
            
    global_start = max(0, min(pulse_start) - half_window)
    global_stop = min(y.shape[1], max(pulse_start) + half_window)

    y_crop = y[:, global_start:global_stop]

    # Zero-pad reference to the same length
    x_crop = np.pad(
        x_crop,
        (0, max(0, y_crop.shape[1] - len(x_crop)))
    )
    return x_crop, y_crop