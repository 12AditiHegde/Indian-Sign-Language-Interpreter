
import json
from pathlib import Path

history_path = Path("models/training_history_padded.json")

with open(history_path, "r", encoding="utf-8") as file:
    history = json.load(file)

best_epoch = min(
    range(len(history["val_loss"])),
    key=lambda i: history["val_loss"][i]
)

print("\nTRAINING HISTORY ANALYSIS")
print("=" * 45)

print("Total epochs:", len(history["loss"]))
print("Best epoch:", best_epoch + 1)

print("\nAt best epoch:")
print("Training loss:", round(history["loss"][best_epoch], 4))
print("Validation loss:", round(history["val_loss"][best_epoch], 4))
print("Training accuracy:", round(history["accuracy"][best_epoch] * 100, 2), "%")
print("Validation accuracy:", round(history["val_accuracy"][best_epoch] * 100, 2), "%")

print("\nFinal epoch:")
print("Training accuracy:", round(history["accuracy"][-1] * 100, 2), "%")
print("Validation accuracy:", round(history["val_accuracy"][-1] * 100, 2), "%")

print("\nAnalysis completed!")
