"""Trains the vehicle-recognition CNN.

This is a cleaned-up, parameterized rewrite of the original cep.py Colab
notebook export. Key fixes vs. the original:
  - No hardcoded Colab/Drive paths (pass --train_dir / --val_dir instead).
  - No hardcoded class count (inferred from the dataset).
  - Adam's learning-rate kwarg fixed (`learning_rate=`, `lr=` is removed in
    modern Keras/TF).
  - ReduceLROnPlateau's min_lr fixed (was set *above* the initial LR, which
    made it a no-op).
  - steps_per_epoch / validation_steps computed from the actual number of
    samples instead of magic numbers.
  - class_indices (the mapping flow_from_directory assigns) is saved to
    JSON next to the model, so predict.py can't get the label order wrong.
  - class_weight is computed automatically to reduce the impact of the
    dataset's class imbalance (e.g. Truck has ~8x more images than train).
  - EarlyStopping + ModelCheckpoint added alongside ReduceLROnPlateau.

Usage (after running data/prepare_dataset.py):
    python src/train.py \
        --train_dir /content/drive/MyDrive/vehicle_data/training_set \
        --val_dir   /content/drive/MyDrive/vehicle_data/validation_set \
        --output_dir /content/drive/MyDrive/vehicle_model \
        --epochs 60
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_model

SEED = 2019


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_generators(train_dir, val_dir, img_size, batch_size, augment):
    if augment:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1.0 / 255)

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        batch_size=batch_size,
        class_mode="categorical",
        target_size=img_size,
        seed=SEED,
    )
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        batch_size=batch_size,
        class_mode="categorical",
        target_size=img_size,
        seed=SEED,
    )
    return train_generator, val_generator


def get_class_weights(train_generator):
    labels = train_generator.classes
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return dict(zip(classes.tolist(), weights.tolist()))


def plot_history(history, output_dir: Path):
    for metric, val_metric, title, fname in [
        ("acc", "val_acc", "Model accuracy", "accuracy.png"),
        ("accuracy", "val_accuracy", "Model accuracy", "accuracy.png"),
        ("loss", "val_loss", "Model loss", "loss.png"),
    ]:
        if metric not in history.history:
            continue
        plt.figure()
        plt.plot(history.history[metric])
        plt.plot(history.history[val_metric])
        plt.title(title)
        plt.ylabel(metric)
        plt.xlabel("epoch")
        plt.legend(["train", "val"], loc="upper left")
        plt.savefig(output_dir / fname)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--output_dir", default="./output", help="Where to save the model, class map, and plots")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no_augment", action="store_true", help="Disable training-time data augmentation")
    args = parser.parse_args()

    set_seeds()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_size = (args.img_size, args.img_size)
    train_generator, val_generator = build_generators(
        args.train_dir, args.val_dir, img_size, args.batch_size, augment=not args.no_augment
    )

    num_classes = len(train_generator.class_indices)
    print(f"Found {num_classes} classes: {train_generator.class_indices}")

    # Save the label mapping so predict.py always matches training order.
    class_map_path = output_dir / "class_indices.json"
    idx_to_class = {v: k for k, v in train_generator.class_indices.items()}
    with open(class_map_path, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"Saved class mapping to {class_map_path}")

    model = build_model(num_classes=num_classes, input_shape=(args.img_size, args.img_size, 3))
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path = output_dir / "vehicle_model.keras"
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-6),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    class_weight = get_class_weights(train_generator)
    print(f"Class weights (to offset dataset imbalance): {class_weight}")

    # steps_per_epoch / validation_steps are intentionally omitted: both
    # generators are Keras Sequences with a well-defined __len__, so
    # model.fit derives the correct step count itself. Passing an
    # under-estimate here (e.g. samples // batch_size, which drops the
    # last partial batch) is what caused an "input ran out of data"
    # warning on later epochs in testing.
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )

    results = model.evaluate(val_generator)
    print("validation loss, validation acc:", results)

    # ModelCheckpoint already saved the best epoch; also save the final
    # weights explicitly in case save_best_only never triggered (e.g. a
    # very short run).
    model.save(str(model_path))
    print(f"Saved model to {model_path}")

    plot_history(history, output_dir)
    print(f"Saved training curves to {output_dir}")


if __name__ == "__main__":
    main()
