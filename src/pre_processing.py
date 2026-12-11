import numpy as np
from scipy.ndimage import uniform_filter1d


def pulse_candidates(y, threshold=0.3, window=100,
                     min_duration=30):

    y = np.asarray(y, dtype=float)

    if not np.all(np.isfinite(y)):
        raise ValueError("Invalid signal samples")

    # Remove DC offset
    y = y - np.median(y)

    # Calculate RMS envelope
    envelope = np.sqrt(
        np.maximum(uniform_filter1d(
            y**2, size=window, mode="constant"
        ), 0)
    )

    # Robust noise floor estimation
    noise_floor = np.median(envelope)

    mad = np.median(np.abs(envelope - noise_floor))
    noise_std = 1.4826 * mad

    # Robust peak estimate
    peak = np.percentile(envelope, 99.9)

    if peak <= np.finfo(float).eps:
        return np.array([], dtype=int)

    # Adaptive threshold
    detection_threshold = max(
        threshold * peak,
        noise_floor + 6 * noise_std
    )

    above = envelope > detection_threshold

    # Find consecutive regions above threshold
    edges = np.diff(
        above.astype(int), prepend=0, append=0
    )

    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0]

    # Reject short threshold crossings
    valid = (stops - starts) >= min_duration

    return starts[valid]


def pulse_detection(y, threshold=0.3, window=100,
                    min_duration=30):

    starts = pulse_candidates(
        y, threshold, window, min_duration
    )

    if len(starts) == 0:
        raise ValueError("No valid pulse detected")

    return starts[0]

def pulse_isolation(x, y, threshold, beacon_frequency,
                    sample_rate, max_delay=0.025):

    half_window = int(
        sample_rate / (5 * beacon_frequency)
    )

    max_delay_samples = int(max_delay * sample_rate)

    # Detect candidate pulses for every microphone
    candidates = [
        pulse_candidates(y_i, threshold)
        for y_i in y
    ]

    if any(len(c) == 0 for c in candidates):
        raise ValueError("Missing pulse on a microphone")

    # Possible earliest arrival times
    anchors = np.unique(np.concatenate(candidates))

    pulse_start = None

    for anchor in anchors:

        starts = []

        for c in candidates:

            valid = c[
                (c >= anchor) &
                (c <= anchor + max_delay_samples)
            ]

            if len(valid) == 0:
                break

            starts.append(valid[0])

        if len(starts) != y.shape[0]:
            continue

        # Reject incomplete recording windows
        global_start = min(starts) - half_window
        global_stop = max(starts) + half_window

        if global_start < 0:
            continue

        if global_stop > y.shape[1]:
            continue

        pulse_start = starts
        break

    if pulse_start is None:
        raise ValueError("No common complete pulse found")

    # Common cropping window for all microphones
    y_crop = y[:, global_start:global_stop]

    # A short reference is a single clean pulse: use it whole
    if len(x) < y_crop.shape[1]:
        return x, y_crop

    # Find a complete reference pulse
    ref_candidates = pulse_candidates(x, threshold)

    crop_length = y_crop.shape[1]

    for ref_start in ref_candidates:

        start = ref_start - half_window
        stop = start + crop_length

        if start >= 0 and stop <= len(x):

            x_crop = x[start:stop]

            return x_crop, y_crop

    raise ValueError("No complete reference pulse found")