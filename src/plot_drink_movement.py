import numpy as np
import matplotlib.pyplot as plt

path = (
    "outputs/landmarks_v2/drink/"
    "drink__ISL500__00081__Drink__session106__clip016.npy"
)

data = np.load(path)

detected = np.any(data != 0, axis=(1, 2, 3))
frames = np.where(detected)[0]

movement = []
frame_numbers = []

for a, b in zip(frames[:-1], frames[1:]):
    if b == a + 1:
        value = np.mean(np.abs(data[b] - data[a]))
        movement.append(value)
        frame_numbers.append(b + 1)

plt.figure(figsize=(12, 5))
plt.plot(frame_numbers, movement, marker="o")

plt.title("DRINK Sign - Landmark Movement")
plt.xlabel("Video Frame Number")
plt.ylabel("Average Landmark Movement")
plt.grid(True)

plt.show()