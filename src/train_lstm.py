
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "lstm_dataset_masked.npz"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_masked.json"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "isl_lstm_masked.keras"
BEST_MODEL_PATH = MODEL_DIR / "isl_lstm_masked_best.keras"

EPOCHS = 100
BATCH_SIZE = 16
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def load_data():

    print("\nLOADING MASKED DATASET")

    data = np.load(DATA_PATH)

    X_train = data["X_train"].astype(np.float32)
    X_val = data["X_val"].astype(np.float32)
    X_test = data["X_test"].astype(np.float32)

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)
    print("Classes:", len(class_names))

    assert np.all(X_train.shape[1:] == (160, 126))
    assert np.all(X_val.shape[1:] == (160, 126))
    assert np.all(X_test.shape[1:] == (160, 126))

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        class_names
    )


def build_model(number_of_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(160, 126)),

        # Ignore only frames filled entirely with -1.
        tf.keras.layers.Masking(mask_value=-1.0),

        tf.keras.layers.LSTM(
            64,
            return_sequences=True
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.LSTM(32),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(64, activation="relu"),

        tf.keras.layers.Dense(
            number_of_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(model, X_train, y_train, X_val, y_val):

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

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]

    print("\nSTARTING MODEL TRAINING")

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

    return history


def save_history(history):

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    history_path = MODEL_DIR / "training_history_masked.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=4)

    print("\nHistory saved:", history_path)


def evaluate_model(model, X_test, y_test, class_names):

    print("\nTEST EVALUATION")

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    probabilities = model.predict(X_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT\n")
    print(report)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(class_names))
    )

    with open(
        MODEL_DIR / "classification_report_masked.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    np.save(
        MODEL_DIR / "confusion_matrix_masked.npy",
        matrix
    )


def main():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        class_names
    ) = load_data()

    model = build_model(len(class_names))

    print("\nMODEL SUMMARY")
    model.summary()

    history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    save_history(history)

    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

    evaluate_model(
        best_model,
        X_test,
        y_test,
        class_names
    )

    best_model.save(MODEL_PATH)

    print("\nBEST MODEL SAVED:", MODEL_PATH)
    print("\nTRAINING COMPLETED")


if __name__ == "__main__":
    main()
