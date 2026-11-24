import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

def position(tdoa, mic_position, car_height, speed_of_sound):
    reference_microphone = np.argmin(tdoa)
    d = speed_of_sound * tdoa

    def residual(p):
        position = np.array([p[0], p[1], car_height])

        R = np.linalg.norm(position - mic_position, axis=1)

        return R - R[reference_microphone] - d

    p0 = np.mean(mic_position[:, :2], axis=0)

    result = least_squares(residual, p0)

    return result.x


