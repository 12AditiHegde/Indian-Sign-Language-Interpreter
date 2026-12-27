
import numpy as np
from pathlib import Path

# Locate the saved landmark file
file_path = Path("outputs/landmarks/hello_sample.npy")

# Load the extracted data
data = np.load(file_path)

print("LANDMARK DATA INSPECTION")
print("------------------------")

print("Data shape:", data.shape)
print("Data type:", data.dtype)
print("Total coordinate values:", data.size)

# Check the first frame
first_frame = data[0]

print("\nFirst frame shape:", first_frame.shape)
print("First hand coordinates:")
print(first_frame[0])

# Check for missing-hand frames
empty_frames = np.all(data == 0, axis=(1, 2, 3))
print("\nFrames with no detected hands:", np.sum(empty_frames))
