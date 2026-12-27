
import numpy as np
import glob

words = ["hospital", "yes"]

for word in words:
    files = glob.glob(f"data/selected_20_words/{word}/*.npy")

    movements = []
    detection_rates = []

    for file in files:
        x = np.load(file)

        detected = np.any(x != 0, axis=(1, 2, 3))
        detection_rates.append(detected.mean() * 100)

        # Compare only consecutive frames with detected hands
        valid_pairs = detected[:-1] & detected[1:]

        if np.any(valid_pairs):
            differences = np.abs(np.diff(x, axis=0))
            movements.append(differences[valid_pairs].mean())

    print(f"\n{word.upper()}")
    print("Videos:", len(files))
    print("Average detection:", round(np.mean(detection_rates), 2), "%")
    print("Average movement:", round(np.mean(movements), 5))
    print("Videos with measurable movement:", len(movements))
