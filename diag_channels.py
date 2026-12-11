"""Plot the estimated channels |h_i| for one recording, with:
- the largest peak (old code),
- the first peak above half the maximum (new code),
- the arrival expected from the true position.

Run from the module-3 folder:  python diag_channels.py 4
(the number is the index into car_positions in config.json)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fft import fft, ifft

from src.configuration import load_config
from src.acquisition import load_recordings
from src.pre_processing import pulse_isolation

k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
Lhat, alpha = 5000, 0.01

cfg = load_config()
fs, c = cfg["sample_rate"], cfg["speed_of_sound"]
mics = cfg["mic_positions"]
car = np.array([*np.array(cfg["car_positions"][k]) / 100, cfg["car_height"]])

x = wavfile.read("Recordings/TestRecordings/refsignal.wav")[1]
y = load_recordings(cfg["car_positions"])[k]
x_c, y_c = pulse_isolation(x, y, 0.2, cfg["beacon_frequency"], fs)

N = max(len(x_c), y_c.shape[1]) + Lhat
X = fft(np.pad(x_c, (0, N - len(x_c))))
lam = alpha * np.max(np.abs(X) ** 2)
shift = N // 2
lags = np.arange(N) - shift            # lag axis after rolling

R = np.linalg.norm(mics - car, axis=1)
expected = (R - R.min()) / c * fs      # expected TDOA in samples

old, new, hs = [], [], []
for yi in y_c:
    Y = fft(np.pad(yi, (0, N - len(yi))))
    h = np.abs(ifft(Y * np.conj(X) / (np.abs(X) ** 2 + lam)))
    h_t = np.roll(h, shift)
    hs.append(h_t / h_t.max())
    o = np.argmax(h)                    # old: index 0..N-1
    old.append(o)
    j = np.argmax(h_t >= 0.5 * h_t.max())
    while j + 1 < N and h_t[j + 1] > h_t[j]:
        j += 1
    new.append(j - shift)

old, new = np.array(old), np.array(new)
# common offset: median of (new pick - expected), robust to one or two bad picks
offset = np.median(new - expected)

print(f"recording {k}: true position {car[:2]*100} cm")
print("expected TDOA      :", np.round(expected, 1))
print("old raw TOA (argmax):", old)
print("new raw TOA (lags)  :", new)
print("offset (median)     :", round(offset, 1))
print("new - expected - off:", np.round(new - expected - offset, 1))

lo, hi = int(offset) - 150, int(offset + expected.max()) + 250
fig, axes = plt.subplots(len(hs), 1, figsize=(11, 9), sharex=True)
for i, ax in enumerate(axes):
    ax.plot(lags, hs[i], lw=0.8, color="0.3")
    ax.axhline(0.5, color="0.7", ls=":", lw=0.8)
    ax.axvline(expected[i] + offset, color="tab:green", lw=1.5, label="expected")
    ax.axvline(new[i], color="tab:blue", ls="--", lw=1.2, label="first > half max")
    o = old[i] if old[i] < shift else old[i] - N
    ax.axvline(o, color="tab:red", ls=":", lw=1.5, label="largest peak")
    ax.set_xlim(lo, hi)
    ax.set_ylabel(f"mic {i}")
    if i == 0:
        ax.legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("lag (samples)")
fig.suptitle(f"|h| per microphone, recording {k} at {car[:2]*100} cm")
fig.tight_layout()
plt.show()