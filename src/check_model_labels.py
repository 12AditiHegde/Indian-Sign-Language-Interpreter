
import json
from pathlib import Path

LABEL_PATH = Path(
    "data/processed/label_classes_masked.json"
)

with open(LABEL_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("\nMODEL CLASS LABELS")
print("=" * 35)

for index, name in enumerate(class_names):
    print(f"{index}: {name}")

print("\nTotal classes:", len(class_names))
