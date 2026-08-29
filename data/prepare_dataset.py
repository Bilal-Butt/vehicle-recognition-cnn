"""Splits a dataset of class-labeled image folders into training/validation
directories that Keras's ImageDataGenerator.flow_from_directory can consume.

Expected input layout (one folder per class, images directly inside):

    raw_dir/
        Aeroplane/*.jpg
        Bus/*.jpg
        Car/*.jpg
        motorcycle/*.jpg
        train/*.jpg      <- railway "train" class, NOT the training split
        Truck/*.jpg

Output layout (note: split folders are named "training_set" /
"validation_set" rather than "train"/"val" specifically to avoid clashing
with the "train" *class* name, which is a railway train):

    out_dir/
        training_set/<class>/*.jpg
        validation_set/<class>/*.jpg

Usage:
    python data/prepare_dataset.py \
        --raw_dir /content/drive/MyDrive/Dataset \
        --out_dir /content/drive/MyDrive/vehicle_data \
        --val_split 0.2
"""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def split_dataset(raw_dir: Path, out_dir: Path, val_split: float, seed: int, copy: bool):
    random.seed(seed)

    class_dirs = [p for p in sorted(raw_dir.iterdir()) if p.is_dir()]
    if not class_dirs:
        raise SystemExit(f"No class subfolders found in {raw_dir}")

    train_root = out_dir / "training_set"
    val_root = out_dir / "validation_set"

    summary = {}
    for class_dir in class_dirs:
        images = [p for p in class_dir.iterdir() if p.suffix in IMAGE_EXTENSIONS]
        if not images:
            print(f"  [skip] {class_dir.name}: no images found")
            continue

        random.shuffle(images)
        n_val = max(1, int(len(images) * val_split)) if len(images) > 1 else 0
        val_images = images[:n_val]
        train_images = images[n_val:]

        train_class_dir = train_root / class_dir.name
        val_class_dir = val_root / class_dir.name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        transfer = shutil.copy2 if copy else shutil.move
        for img in train_images:
            transfer(str(img), str(train_class_dir / img.name))
        for img in val_images:
            transfer(str(img), str(val_class_dir / img.name))

        summary[class_dir.name] = (len(train_images), len(val_images))

    print("\nClass distribution (train / val):")
    for name, (n_train, n_val) in summary.items():
        print(f"  {name:12s} {n_train:4d} / {n_val:4d}")

    smallest = min(summary.values(), key=lambda t: t[0] + t[1]) if summary else None
    if smallest and (smallest[0] + smallest[1]) < 50:
        print(
            "\n  Note: at least one class has very few images. Consider "
            "collecting more data for that class, or using class_weight "
            "(train.py does this automatically) to reduce the impact of "
            "the imbalance."
        )

    return train_root, val_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", required=True, help="Folder containing one subfolder per class")
    parser.add_argument("--out_dir", required=True, help="Where to write training_set/ and validation_set/")
    parser.add_argument("--val_split", type=float, default=0.2, help="Fraction of each class reserved for validation")
    parser.add_argument("--seed", type=int, default=2019)
    parser.add_argument("--copy", action="store_true", default=True, help="Copy files instead of moving them (default)")
    parser.add_argument("--move", dest="copy", action="store_false", help="Move files instead of copying")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.is_dir():
        raise SystemExit(f"--raw_dir does not exist: {raw_dir}")

    print(f"Splitting {raw_dir} -> {out_dir} (val_split={args.val_split})")
    split_dataset(raw_dir, out_dir, args.val_split, args.seed, args.copy)
    print("\nDone.")


if __name__ == "__main__":
    main()
