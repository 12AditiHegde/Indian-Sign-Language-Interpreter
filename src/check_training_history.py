
import json
from pathlib import Path

path = Path("models/training_history_masked.json")

with open(path, "r") as file:
    history = json.load(file)

train_acc = history["accuracy"]
val_acc = history["val_accuracy"]
train_loss = history["loss"]
val_loss = history["val_loss"]

best_epoch = min(
    range(len(val_loss)),
    key=lambda i: val_loss[i]
)

print("\nTRAINING HISTORY ANALYSIS")
print("=" * 40)
print("Total epochs:", len(train_acc))
print("Best epoch:", best_epoch + 1)

print("\nAt best epoch:")
print("Training accuracy:", round(train_acc[best_epoch] * 100, 2), "%")
print("Validation accuracy:", round(val_acc[best_epoch] * 100, 2), "%")
print("Training loss:", round(train_loss[best_epoch], 4))
print("Validation loss:", round(val_loss[best_epoch], 4))

print("\nAt final epoch:")
print("Training accuracy:", round(train_acc[-1] * 100, 2), "%")
print("Validation accuracy:", round(val_acc[-1] * 100, 2), "%")
print("Training loss:", round(train_loss[-1], 4))
print("Validation loss:", round(val_loss[-1], 4))
