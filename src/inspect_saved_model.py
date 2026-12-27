
from pathlib import Path
import tensorflow as tf

MODEL_PATH = Path("models/isl_lstm_masked.keras")

print("\nSAVED MODEL INSPECTION")
print("=" * 45)

model = tf.keras.models.load_model(MODEL_PATH)

model.summary()

print("\nInput shape:", model.input_shape)
print("Output shape:", model.output_shape)

print("\nModel inspection completed!")
