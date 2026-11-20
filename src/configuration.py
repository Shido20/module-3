import json
from pathlib import Path
import numpy as np

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

def configure_microphones():
    n = int(input("Number of microphones: "))

    positions = []

    for i in range(n):
        print(f"\nMicrophone {i + 1}")

        x = float(input("  X position (m): "))
        y = float(input("  Y position (m): "))
        z = float(input("  Z position (m): "))

        positions.append([x, y, z])

    # Load existing configuration
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    # Update only microphone positions
    config["mic_positions"] = positions

    # Save configuration
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)

    print("\nConfiguration saved.")

def load_config():
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    config["mic_positions"] = np.array(
        config["mic_positions"], dtype=float
    )

    return config