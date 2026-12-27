from pathlib import Path
import numpy as np
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "outputs" / "normalized_landmarks"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 160
RANDOM_STATE = 42
PADDING_VALUE = -1.0


def normalize_sequence(landmarks):

    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 6):
        raise ValueError(
            f"Unexpected landmark shape: {landmarks.shape}"
        )

    landmarks = np.nan_to_num(
        landmarks,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    total_frames = len(landmarks)

    if total_frames == 0:
        raise ValueError("Empty video detected")

    # Reduce longer videos to 160 frames
    if total_frames > SEQUENCE_LENGTH:

        indices = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH
        ).astype(int)

        landmarks = landmarks[indices]

    # Pad shorter videos with -1
    elif total_frames < SEQUENCE_LENGTH:

        padding = np.full(
            (
                SEQUENCE_LENGTH - total_frames,
                2,
                21,
                6
            ),
            PADDING_VALUE,
            dtype=np.float32
        )

        landmarks = np.concatenate(
            [landmarks, padding],
            axis=0
        )

    # Flatten each frame
    return landmarks.reshape(
        SEQUENCE_LENGTH,
        252
    ).astype(np.float32)


def load_dataset():

    X = []
    labels = []

    print("Loading normalized landmarks...\n")

    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        word = word_folder.name

        files = sorted(word_folder.glob("*.npy"))

        print(f"Loading {word}: {len(files)} videos")

        for file_path in files:

            landmarks = np.load(file_path)

            sequence = normalize_sequence(landmarks)

            X.append(sequence)

            labels.append(word)

    X = np.stack(X).astype(np.float32)

    labels = np.array(labels)

    return X, labels


def encode_labels(labels):

    encoder = LabelEncoder()

    y = encoder.fit_transform(labels)

    class_names = encoder.classes_.tolist()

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

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


def save_dataset(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    class_names
):

    output_file = OUTPUT_DIR / "lstm_dataset_normalized.npz"

    np.savez_compressed(
        output_file,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    label_file = OUTPUT_DIR / "label_classes_normalized.json"

    with open(label_file, "w") as f:
        json.dump(class_names, f, indent=4)

    print("\nDataset saved successfully!")


def main():

    X, labels = load_dataset()

    y, class_names = encode_labels(labels)

    print("\n========== DATASET INFORMATION ==========")

    print("Total videos:", len(X))
    print("Number of classes:", len(class_names))
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Features per frame:", 252)

    splits = split_dataset(X, y)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = splits

    print("\n========== SPLIT INFORMATION ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print("\n========== PADDING INFORMATION ==========")

    print(
        "Training padded frames:",
        np.sum(np.all(X_train == PADDING_VALUE, axis=2))
    )

    print(
        "Validation padded frames:",
        np.sum(np.all(X_val == PADDING_VALUE, axis=2))
    )

    print(
        "Testing padded frames:",
        np.sum(np.all(X_test == PADDING_VALUE, axis=2))
    )

    save_dataset(*splits, class_names)

    print("\nClasses:")

    for index, word in enumerate(class_names):
        print(index, word)

    print("\nNormalized LSTM dataset preparation completed!")


if __name__ == "__main__":
    main()