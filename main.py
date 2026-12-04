import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from IPython.display import Audio

from src.configuration import configure_microphones, load_config
from src.acquisition import load_recordings
from src.pre_processing import pulse_isolation
from src. estimation import estimate_tdoa
from src.positioning import locate

def main():
    command = sys.argv[1]

    if command == "config":
        configure_microphones()

    elif command == "run":
        config = load_config()

        mic_positions = config["mic_positions"]
        car_positions = config["car_positions"]
        beacon_frequency = config["beacon_frequency"]
        car_height = config["car_height"]
        speed_of_sound = config["speed_of_sound"]
        sample_rate = config["sample_rate"]


        print("Starting position tracking...")
        #print("Microphone positions:")
        #print(mic_positions)

        x = wavfile.read("Recordings/TestRecordings/refsignal.wav")[1]
        y = load_recordings(car_positions)
        x_crop, y_crop = pulse_isolation(x, y[4], 0.2, beacon_frequency, sample_rate)

        ## PLOTTING
        #t = np.arange(y_crop.shape[1]) / sample_rate

        #plt.figure(figsize=(12, 8))

        ## Reference signal
        #plt.subplot(6, 1, 1)
        #plt.plot(np.arange(len(x_crop)) / sample_rate, x_crop)
        #plt.title("Reference Signal")
        #plt.grid(True)

        ## Five microphone recordings
        #for i in range(y_crop.shape[0]):
        #    plt.subplot(6, 1, i + 2)
        #    plt.plot(t, y_crop[i])
        #    plt.title(f"Microphone {i}")
        #    plt.grid(True)

        #plt.xlabel("Time (s)")
        #plt.tight_layout()
        #plt.show()

        tdoa = estimate_tdoa(x_crop, y_crop, 5000, 0.01, sample_rate)
        print("tdoa: ", tdoa)
        location = locate(tdoa, mic_positions, car_height, speed_of_sound)
        
        print("location: ", location)

    else:
        print(f"Unknown command: {command}")


if __name__ == "__main__":
    main()




