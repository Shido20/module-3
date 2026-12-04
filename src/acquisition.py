from pathlib import Path
import numpy as np
from scipy.io import wavfile

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "Recordings" / "TestRecordings"


def load_recordings(car_positions):
    recordings = []
    sample_rate = None

    for x, y in car_positions:
        filename = f"record_x{x}_y{y}.wav"
        filepath = RECORDINGS_DIR / filename

        fs, signal = wavfile.read(filepath)

        if signal.ndim != 2 or signal.shape[1] != 5:
            raise ValueError(f"{filename} must contain 5 channels")

        if sample_rate is None:
            sample_rate = fs
        elif fs != sample_rate:
            raise ValueError("Recordings have different sample rates")

        # (n_samples, 5) -> (5, n_samples)
        recordings.append(signal.T)

    return np.stack(recordings)