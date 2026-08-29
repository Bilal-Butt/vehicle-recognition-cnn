"""Runs inference with a trained vehicle-recognition model on one or more
images.

Cleaned-up rewrite of the original test.py. Key fixes vs. the original:
  - Removed the dependency on `google.colab.patches.cv2_imshow` (Colab-only)
    so this also runs as a plain script / locally; use matplotlib instead.
  - The class-index -> class-name mapping is loaded from the JSON file
    train.py saves, instead of a hardcoded dict that could silently
    mismatch flow_from_directory's alphabetical ordering.
  - Accepts a single image or a whole folder of images.

Usage:
    python src/predict.py \
        --model /content/drive/MyDrive/vehicle_model/vehicle_model.keras \
        --class_map /content/drive/MyDrive/vehicle_model/class_indices.json \
        --image /content/drive/MyDrive/some_photo.jpg
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def load_class_map(path: str) -> dict:
    with open(path) as f:
        raw = json.load(f)
    # JSON keys are always strings; convert back to int class indices.
    return {int(k): v for k, v in raw.items()}


def predict_image(model, class_map, image_path: Path, img_size: int, show: bool):
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"  [skip] could not read {image_path}")
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size))
    img_norm = img_resized.astype("float32") / 255.0

    preds = model.predict(np.expand_dims(img_norm, axis=0), verbose=0)[0]
    top_idx = int(np.argmax(preds))
    label = class_map.get(top_idx, f"class_{top_idx}")
    confidence = float(preds[top_idx])

    print(f"{image_path.name}: {label} ({confidence:.1%})")

    if show:
        plt.figure()
        plt.imshow(img_rgb)
        plt.title(f"{label} ({confidence:.1%})")
        plt.axis("off")
        plt.show()

    return label, confidence


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Path to the trained .keras (or .h5) model")
    parser.add_argument("--class_map", required=True, help="Path to class_indices.json saved by train.py")
    parser.add_argument("--image", required=True, help="Path to a single image or a folder of images")
    parser.add_argument("--img_size", type=int, default=96)
    parser.add_argument("--no_show", action="store_true", help="Don't display images (useful outside notebooks)")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    class_map = load_class_map(args.class_map)

    image_path = Path(args.image)
    if image_path.is_dir():
        targets = sorted(p for p in image_path.iterdir() if p.suffix in IMAGE_EXTENSIONS)
    else:
        targets = [image_path]

    for target in targets:
        predict_image(model, class_map, target, args.img_size, show=not args.no_show)


if __name__ == "__main__":
    main()
