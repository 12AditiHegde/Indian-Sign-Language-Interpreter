
from pathlib import Path
import numpy as np
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 160
RANDOM_STATE = 42
PADDING_VALUE = -1.0


def normalize_sequence(landmarks):

    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(f"Unexpected shape: {landmarks.shape}")

    landmarks = np.nan_to_num(
        landmarks,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    total_frames = len(landmarks)

    if total_frames == 0:
        raise ValueError("Empty sequence")

    if total_frames > SEQUENCE_LENGTH:

        indices = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH
        ).astype(int)

        landmarks = landmarks[indices]

    elif total_frames < SEQUENCE_LENGTH:

        padding = np.full(
            (SEQUENCE_LENGTH - total_frames, 2, 21, 3),
            PADDING_VALUE,
            dtype=np.float32
        )

        landmarks = np.concatenate(
            [landmarks, padding],
            axis=0
        )

    return landmarks.reshape(
        SEQUENCE_LENGTH,
        126
    ).astype(np.float32)


def load_dataset():

    X = []
    labels = []

    print("\nLOADING MASKED DATASET\n")

    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        count = 0

        for file_path in sorted(word_folder.glob("*.npy")):

            try:
                landmarks = np.load(file_path)
                sequence = normalize_sequence(landmarks)

                X.append(sequence)
                labels.append(word_folder.name)

                count += 1

            except Exception as error:
                print("ERROR:", file_path.name, error)

        print(f"{word_folder.name}: {count} samples")

    if not X:
        raise ValueError("No valid samples found")

    X = np.stack(X).astype(np.float32)
    labels = np.array(labels)

    print("\nTotal samples:", len(X))
    print("Dataset shape:", X.shape)

    return X, labels


def encode_labels(labels):

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    class_names = encoder.classes_.tolist()

    print("\nClasses:", class_names)

    return y, class_names


def split_dataset(X, y):

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nTRAINING:", X_train.shape)
    print("VALIDATION:", X_val.shape)
    print("TESTING:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_dataset(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    class_names
):

    np.savez_compressed(
        OUTPUT_DIR / "lstm_dataset_masked.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    with open(
        OUTPUT_DIR / "label_classes_masked.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(class_names, file, indent=4)

    print("\nMasked dataset saved successfully!")
    print("Padding value:", PADDING_VALUE)


def main():

    X, labels = load_dataset()

    y, class_names = encode_labels(labels)

    splits = split_dataset(X, y)

    save_dataset(*splits, class_names)

    print("\nMASKED DATASET PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()
