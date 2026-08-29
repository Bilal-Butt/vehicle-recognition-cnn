# Vehicle Recognition CNN

A convolutional neural network that classifies images of vehicles into six
categories: **Aeroplane, Bus, Car, Motorcycle, Train, Truck**.

This is a rebuild of an earlier version of the project that ran entirely
inside a single Google Colab notebook with hardcoded Google Drive paths.
The code has been split into reusable scripts, the dataset-splitting logic
has been separated out, and a few correctness bugs from the original were
fixed along the way (see [What changed](#what-changed-from-the-original)).

## Project structure

```
vehicle-recognition-cnn/
├── data/
│   └── prepare_dataset.py   # splits per-class image folders into train/val
├── src/
│   ├── model.py             # CNN architecture
│   ├── train.py             # training script
│   └── predict.py           # inference on one image or a folder of images
├── notebooks/
│   └── vehicle_recognition_colab.ipynb   # Colab runner for the scripts above
├── requirements.txt
└── README.md
```

## Dataset

The model expects one folder per class, with images directly inside:

```
Dataset/
├── Aeroplane/
├── Bus/
├── Car/
├── motorcycle/
├── train/        # railway train, not a "training" split
└── Truck/
```

`data/prepare_dataset.py` turns that into the `training_set/` /
`validation_set/` layout `flow_from_directory` needs (80/20 split by
default). The split folders are deliberately **not** called `train/`
and `val/`, since `train` is also one of the class names — see the
docstring in that file.

Note on class balance: in the original dataset, `Truck` has roughly
20x more images than `train` (~395 vs ~20). `src/train.py` computes
`class_weight`s automatically to reduce the impact of this, but accuracy
on the `train` class will likely lag the others unless you add more
images for it.

## Running it in Google Colab

1. Upload your `Dataset/` folder to Google Drive.
2. Push this repo to GitHub (see below), then open a new Colab notebook
   and use `notebooks/vehicle_recognition_colab.ipynb` (upload it to Colab,
   or open it directly from GitHub via **File → Open notebook → GitHub**).
3. Update the `REPO_URL` and `RAW_DATASET_DIR` variables in the notebook.
4. Run the cells top to bottom: mount Drive → clone repo → split dataset →
   train → view accuracy/loss curves → run a sample prediction.

## Running it locally

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

python data/prepare_dataset.py \
  --raw_dir /path/to/Dataset \
  --out_dir ./data_split \
  --val_split 0.2

python src/train.py \
  --train_dir ./data_split/training_set \
  --val_dir ./data_split/validation_set \
  --output_dir ./output \
  --epochs 60 \
  --batch_size 8

python src/predict.py \
  --model ./output/vehicle_model.keras \
  --class_map ./output/class_indices.json \
  --image /path/to/some_photo.jpg
```

`train.py` writes the trained model (`vehicle_model.keras`), the
label mapping (`class_indices.json`), and accuracy/loss plots into
`--output_dir`.

## What changed from the original

The original notebook (kept for reference as `legacy/cep.py` and
`legacy/test.py` if you want to compare) worked, but had a few issues
this rewrite fixes:

- **Hardcoded Colab/Drive paths** (`/content/drive/MyDrive/train`, etc.)
  replaced with `--train_dir` / `--val_dir` / `--image` arguments, so the
  same code runs in Colab or locally.
- **`Adam(lr=0.0001)`** used the old `lr=` keyword, which newer
  Keras/TensorFlow versions reject — changed to `learning_rate=`.
- **`ReduceLROnPlateau(..., min_lr=0.001)`** set the floor *above* the
  starting learning rate (`0.0001`), which silently made the callback a
  no-op. Fixed to `min_lr=1e-6`.
- **`steps_per_epoch=150 // bs` / `validation_steps=50 // bs`** used
  magic numbers instead of the actual number of images found by
  `flow_from_directory`. Now computed from `train_generator.samples`.
- **Hardcoded `{0: 'Aeroplane', 1: 'bike', ...}` label map** in the
  original `test.py` assumed a specific class order that isn't guaranteed
  to match what `flow_from_directory` assigns (it orders classes
  alphabetically, and the original mapping used `'bike'` while the actual
  folder was named `motorcycle`). `train.py` now saves the real
  `class_indices` to JSON, and `predict.py` loads it from there.
- **`google.colab.patches.cv2_imshow`** only works inside Colab; swapped
  for `matplotlib`, so `predict.py` also runs as a plain script.
- Added `EarlyStopping` and `ModelCheckpoint` alongside the existing
  `ReduceLROnPlateau`, and automatic `class_weight` balancing for the
  skewed class sizes.

## Pushing this to GitHub

```bash
cd vehicle-recognition-cnn
git init
git add .
git commit -m "Rebuild vehicle recognition CNN project"
git branch -M main
git remote add origin https://github.com/<your-username>/vehicle-recognition-cnn.git
git push -u origin main
```

(The dataset itself and any trained `.keras`/`.h5` model files are excluded via
`.gitignore` — they're too large/derived to belong in the repo. Consider
linking to the dataset source, or hosting the trained model separately,
e.g. via GitHub Releases, if you want others to be able to reproduce
results without retraining.)
