from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Input,
    Masking,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "lstm_dataset_normalized.npz"
)

LABEL_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "label_classes_normalized.json"
)

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "isl_lstm_normalized_best.keras"
FINAL_MODEL_PATH = MODEL_DIR / "isl_lstm_normalized.keras"

HISTORY_PATH = MODEL_DIR / "training_history_normalized.json"

SEQUENCE_LENGTH = 160
FEATURES = 252
PADDING_VALUE = -1.0

EPOCHS = 100
BATCH_SIZE = 16


def load_dataset():

    data = np.load(DATA_FILE)

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    with open(LABEL_FILE, "r") as file:
        class_names = json.load(file)

    print("Dataset loaded successfully!")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        class_names
    )


def build_model(number_of_classes):

    model = Sequential([
        Input(shape=(SEQUENCE_LENGTH, FEATURES)),

        Masking(mask_value=PADDING_VALUE),

        LSTM(64, return_sequences=True),

        Dropout(0.3),

        LSTM(32),

        Dropout(0.3),

        Dense(64, activation="relu"),

        Dense(number_of_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        class_names
    ) = load_dataset()

    print("\n========== MODEL INFORMATION ==========")

    print("Classes:", len(class_names))
    print("Features:", FEATURES)
    print("Sequence length:", SEQUENCE_LENGTH)

    model = build_model(len(class_names))

    model.summary()

    # Calculate class weights
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }

    print("\nClass weights calculated.")

    callbacks = [

        ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]

    print("\n========== TRAINING STARTED ==========\n")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Save training history
    with open(HISTORY_PATH, "w") as file:
        json.dump(history.history, file, indent=4)

    # Load the best validation-loss checkpoint
    best_model = load_model(BEST_MODEL_PATH)

    print("\n========== TEST EVALUATION ==========")

    test_loss, test_accuracy = best_model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Predictions
    predictions = best_model.predict(X_test)

    predicted_labels = np.argmax(
        predictions,
        axis=1
    )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_test,
            predicted_labels,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        )
    )

    print("\n========== CONFUSION MATRIX ==========")

    print(
        confusion_matrix(
            y_test,
            predicted_labels,
            labels=np.arange(len(class_names))
        )
    )

    # Save final model separately
    best_model.save(FINAL_MODEL_PATH)

    print("\n========== TRAINING COMPLETED ==========")

    print("Best model:", BEST_MODEL_PATH)
    print("Final model:", FINAL_MODEL_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()
