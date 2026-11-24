import numpy as np
from scipy.fft import fft, ifft

def estimate_tdoa(x, y, Lhat, alpha, sample_rate): # for x*h = y, return h
    toa = []

    N = max(len(x), y.shape[1]) + Lhat

    x_pad = np.pad(x, (0, N - len(x)))
    X = fft(x_pad)

    lam = alpha * np.max(np.abs(X)**2)

    for i in range(y.shape[0]):
        y_i = y[i]

        y_pad = np.pad(y_i, (0, N - len(y_i)))
        Y = fft(y_pad)

        # Regularized inverse filter
        H = (Y * np.conj(X)) / (np.abs(X)**2 + lam)

        # Estimate impulse response
        h = ifft(H)

        # Delay in seconds
        delay = np.argmax(np.abs(h)) / sample_rate

        toa.append(delay)

    earliest_arrival = np.argmin(toa)

    tdoa = toa - toa[earliest_arrival]

    return np.array(tdoa)

def estimate_distance(tdoa, speed_of_sound, car_height):
    distance = speed_of_sound * tdoa
    distance_proj = np.sqrt(distance**2 - car_height**2)

    return distance_proj

