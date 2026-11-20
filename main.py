import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from IPython.display import Audio

from src.configuration import configure_microphones, load_config
from src.acquisition import load_recordings
from src. estimation import estimate_tdoa, estimate_distance

def main():
    command = sys.argv[1]

    if command == "config":
        configure_microphones()

    elif command == "run":
        config = load_config()

        mic_positions = config["mic_positions"]
        car_positions = config["car_positions"]
        #car_height = config["car_height"]
        #speed_of_sound = config["speed_of_sound"]
        #sample_rate = config["sample_rate"]


        print("Starting position tracking...")
        #print("Microphone positions:")
        #print(mic_positions)

        x = wavfile.read("Recordings/refsignal.wav")[1]
        y = load_recordings(car_positions)

        print(y[0].shape)
        

    else:
        print(f"Unknown command: {command}")


if __name__ == "__main__":
    main()




