"""Train a compact sequence model for the 10-class Indian Sign Language dataset.

Saves:
- Best validation checkpoint: models/isl_10class_best.keras
- Training history JSON:      models/training_history_10class.json
- Training/validation plots:  outputs/training_10class/training_curves.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

try:
    from .preprocessing_10class import FEATURES_PER_FRAME, SEQUENCE_LENGTH
except ImportError:
    from preprocessing_10class import FEATURES_PER_FRAME, SEQUENCE_LENGTH


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DATA_PATH = PROCESSED_DIR / "dataset_10class.npz"
LABEL_PATH = PROCESSED_DIR / "label_classes_10class.json"

MODEL_DIR = PROJECT_DIR / "models"
BEST_MODEL_PATH = MODEL_DIR / "isl_10class_best.keras"
HISTORY_PATH = MODEL_DIR / "training_history_10class.json"
PLOT_DIR = PROJECT_DIR / "outputs" / "training_10class"

RANDOM_SEED = 42
EPOCHS = 120
BATCH_SIZE = 32


def set_seeds(seed=RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset():
    data = np.load(DATA_PATH)
    X_train = data["X_train"].astype(np.float32)
    X_val = data["X_val"].astype(np.float32)
    X_test = data["X_test"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)
    y_val = data["y_val"].astype(np.int64)
    y_test = data["y_test"].astype(np.int64)

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    assert X_train.shape[1:] == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    assert X_val.shape[1:] == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    assert X_test.shape[1:] == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()
    assert np.isfinite(X_test).all()

    return X_train, X_val, X_test, y_train, y_val, y_test, class_names


def build_model(num_classes):
    """Build a compact Conv1D + Bidirectional GRU + Dual-Pooling sequence classifier."""
    inputs = tf.keras.Input(shape=(SEQUENCE_LENGTH, FEATURES_PER_FRAME))

    x = tf.keras.layers.LayerNormalization()(inputs)
    x = tf.keras.layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(5e-4),
    )(x)
    x = tf.keras.layers.SpatialDropout1D(0.25)(x)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(
            48,
            return_sequences=True,
            dropout=0.25,
            kernel_regularizer=tf.keras.regularizers.l2(5e-4),
        )
    )(x)

    avg_pool = tf.keras.layers.GlobalAveragePooling1D()(x)
    max_pool = tf.keras.layers.GlobalMaxPooling1D()(x)
    x = tf.keras.layers.Concatenate()([avg_pool, max_pool])

    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-3),
    )(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="isl_10class_conv_bigru")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(history_dict, output_path):
    """Save training and validation accuracy/loss plots."""
    epochs = np.arange(1, len(history_dict["loss"]) + 1)
    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history_dict["loss"], label="Train loss")
    axes[0].plot(epochs, history_dict["val_loss"], label="Val loss")
    axes[0].axvline(best_epoch, color="green", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[0].set_title("10-Class Model Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [v * 100 for v in history_dict["accuracy"]], label="Train accuracy")
    axes[1].plot(epochs, [v * 100 for v in history_dict["val_accuracy"]], label="Val accuracy")
    axes[1].axvline(best_epoch, color="green", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[1].set_title("10-Class Model Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def main():
    set_seeds()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_dataset()
    num_classes = len(class_names)

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("\n========== TRAINING 10-CLASS MODEL ==========")
    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    history_data = {
        key: [float(v) for v in vals]
        for key, vals in history.history.items()
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=4)

    plot_path = PLOT_DIR / "training_curves.png"
    plot_training_curves(history_data, plot_path)

    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)
    best_epoch = int(np.argmin(history_data["val_loss"]))
    val_loss, val_acc = best_model.evaluate(X_val, y_val_oh, verbose=0)

    print("\n========== VALIDATION CHECKPOINT SUMMARY ==========")
    print(f"Total epochs run:      {len(history_data['loss'])}")
    print(f"Best epoch (val_loss): {best_epoch + 1}")
    print(f"Train acc at best:     {history_data['accuracy'][best_epoch] * 100:.2f}%")
    print(f"Val loss (best ckpt):  {val_loss:.4f}")
    print(f"Val acc (best ckpt):   {val_acc * 100:.2f}%")
    print(f"Best model saved to:   {BEST_MODEL_PATH}")
    print(f"Training plot saved:   {plot_path}")


if __name__ == "__main__":
    main()
