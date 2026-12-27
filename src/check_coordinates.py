
import numpy as np
import glob

words = [
    "drink", "father", "friend", "go", "hello",
    "help", "hospital", "market", "mother", "okay",
    "please", "school", "sister", "sit", "student",
    "tea", "thank_you", "today", "where", "yes"
]

for word in words:
    files = glob.glob(f"data/selected_20_words/{word}/*.npy")

    percentages = []

    for file in files:
        x = np.load(file)

        # A frame contains a detected hand if any landmark
        # coordinate in either hand slot is nonzero.
        detected = np.any(x != 0, axis=(1, 2, 3))

        percentage = detected.mean() * 100
        percentages.append(percentage)

    if percentages:
        print(
            f"{word:12} | Videos: {len(files):2} "
            f"| Average detection: {np.mean(percentages):.2f}%"
        )
