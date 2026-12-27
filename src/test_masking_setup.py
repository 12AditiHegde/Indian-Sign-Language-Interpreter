
import numpy as np
import tensorflow as tf
from pathlib import Path

data_path = Path("data/processed/lstm_dataset_masked.npz")

data = np.load(data_path)

X_train = data["X_train"]

print("\nMASKING VERIFICATION")
print("=" * 40)

# Count padded frames
padding_mask = np.all(X_train == -1.0, axis=2)

total_frames = padding_mask.size
padded_frames = np.sum(padding_mask)

print("Training shape:", X_train.shape)
print("Padded frames:", padded_frames)
print("Real frames:", total_frames - padded_frames)

# Check padding is only at the end of sequences
invalid_sequences = 0

for sequence in X_train:
    mask = np.all(sequence == -1.0, axis=1)

    if np.any(mask):
        first_padding = np.argmax(mask)

        if not np.all(mask[first_padding:]):
            invalid_sequences += 1

print("Sequences with incorrect padding:", invalid_sequences)

# Verify Keras masking
masking_layer = tf.keras.layers.Masking(mask_value=-1.0)

sample = tf.convert_to_tensor(X_train[:2])
generated_mask = masking_layer.compute_mask(sample)

print("Keras masking shape:", generated_mask.shape)
print("Masking test completed!")

if invalid_sequences == 0:
    print("Padding structure is valid.")
else:
    print("WARNING: Padding structure needs investigation.")
