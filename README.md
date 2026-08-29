# 🚗 Vehicle Recognition CNN

*Aeroplane, bus, car, motorcycle, train, or truck? Give it a photo and find out.*

## 👋 So what is this

This is an old project of mine, dug back up. The folder's still called `CEP` from whenever I first built it, and back then it was one giant Colab notebook with my personal Google Drive paths hardcoded straight into the code — which is fine right up until you want to show it to anyone else, or come back to it yourself a year later and have no idea what `/content/drive/MyDrive/train` was even pointing at.

So I rebuilt it. Same core idea, same CNN architecture I originally designed — a plain convolutional network trained from scratch, nothing pretrained, nothing fancy — but this time it's actually a *project* and not just a notebook that only works on my machine. You give it a photo, it tells you whether it's looking at an aeroplane, bus, car, motorcycle, train, or truck.

## 🤷 Why keep a from-scratch CNN instead of just using a pretrained model

Honestly? Partly because that's what I built the first time and I wanted this rebuild to be a fair comparison of "same model, better engineering" rather than a totally different project wearing the old one's name. And partly because there's something satisfying about a small CNN that actually learns from ~800 images instead of leaning on ImageNet. It's not going to win any benchmarks. It gets the job done well enough to be genuinely useful for a small dataset like this, and honestly that's kind of the point of a project like this.

## ✨ What it actually does

- Classifies an image into one of the six vehicle types above
- Tells you how confident it is, not just what it picked
- Shows you the image with the prediction as a caption, so you're not just staring at text
- Automatically downweights the bigger classes during training so the model doesn't just learn to spam "Truck" and call it a day
- Nothing is hardcoded — dataset folder, output folder, epoch count, batch size, all of it is just an argument you pass in
- The Colab notebook walks through the whole thing: mount your Drive, split the data, train, look at the curves, run a prediction

## 📊 How well does it actually work

Genuinely, here are the real numbers from an actual training run, not something I'm rounding up:

- **~60% validation accuracy** across the 6 classes (random guessing would land you around 17%, so it's learning something real)
- Validation loss bottomed out at **1.087**
- It trained for 18 epochs before giving up on itself — I'd set it to run up to 60, but `EarlyStopping` pulled the plug after 12 epochs with no improvement, and rolled back to the best-performing epoch (which was epoch 6) automatically
- The whole model is about 1.28 million parameters, under 5MB
- Took roughly 10 minutes on a free Colab T4

Is 60% amazing? No. Is it what you'd expect from a small hand-built CNN trained on a few hundred images with one class (`Train`) barely represented at all? Pretty much exactly what you'd expect. If I fed it more data, especially more `Train` images, I'd bet on this climbing noticeably.

## 🧠 The architecture

Nothing exotic here:

```
image (96×96, normalized 0–1)
   → Conv2D(16) → MaxPool
   → Conv2D(32) → MaxPool
   → Conv2D(64) → MaxPool
   → Conv2D(128) → MaxPool
   → Flatten
   → Dense(512) → Dropout(0.4)
   → Dense(256) → Dropout(0.2)
   → Dense(6, softmax)
```

Four conv/pool blocks to pull out features, a couple of dense layers with dropout on top so it doesn't just memorize the training set (a real risk when you only have a few hundred images), and a 6-way softmax at the end.

Training setup, if you're curious: Adam optimizer starting at a learning rate of 0.0001, categorical crossentropy loss, batch size of 8, images resized to 96×96. On the training side only, I added some light augmentation — small rotations, shifts, zoom, horizontal flips — since with this little data the model would otherwise just be looking at the same handful of pixels over and over.

## 📂 The dataset

Six classes, and not evenly split at all:

- Truck — ~294 images
- Aeroplane — 200 images
- Bus — 100 images
- Car — 100 images
- Motorcycle — 100 images
- Train — 20 images

Yeah, `Truck` has roughly 15x more images than `Train`. That's not a typo, that's just what I had to work with. It's the reason the training script computes class weights automatically instead of letting the model take the easy road and mostly guess `Truck`/`Aeroplane` whenever it's unsure.

Also — small warning if you're reassembling a dataset like this yourself: I ran into a corrupted image file partway through training that crashed the whole run with an `image file is truncated` error. Turned out one file just wasn't a valid image despite having a `.jpg` extension. Worth keeping in mind if you ever add your own photos to the mix.

## 🗂️ What's in the repo

```
vehicle-recognition-cnn/
│
├── data/
│   └── prepare_dataset.py   ← splits the raw per-class folders into train/val sets
├── src/
│   ├── model.py             ← the CNN, as a function
│   ├── train.py             ← training script
│   └── predict.py           ← run inference on one image or a whole folder
├── notebooks/
│   └── vehicle_recognition_colab.ipynb   ← the Colab version, start to finish
├── legacy/
│   ├── cep.py                ← the original script, kept around for comparison
│   └── test.py                ← same, the original inference code
├── requirements.txt
└── README.md
```

The trained model itself isn't in here — it's a few MB and easily regenerated, so it's gitignored rather than bloating the repo. Same with the dataset. Train it yourself with the steps below and you'll have your own copy in about ten minutes.

## 🚀 Running it

**In Colab (this is how I actually run it):**

1. Upload your dataset to Drive, one folder per class — `Aeroplane/`, `Bus/`, `Car/`, `motorcycle/`, `train/`, `Truck/`
2. Open `notebooks/vehicle_recognition_colab.ipynb`
3. Turn on a GPU: Runtime → Change runtime type → T4
4. Run the cells in order. That's genuinely it.

**Locally, if you'd rather:**

```bash
pip install -r requirements.txt

python data/prepare_dataset.py --raw_dir /path/to/Dataset --out_dir ./data_split --val_split 0.2

python src/train.py \
  --train_dir ./data_split/training_set \
  --val_dir ./data_split/validation_set \
  --output_dir ./output \
  --epochs 60 --batch_size 8

python src/predict.py \
  --model ./output/vehicle_model.keras \
  --class_map ./output/class_indices.json \
  --image /path/to/some_photo.jpg
```

## 🐛 Bugs I fixed along the way

The old code technically worked, but had a few things quietly wrong with it that I only found while rebuilding this:

The `test.py` script had a hardcoded dictionary mapping prediction indices to class names — `{0: 'Aeroplane', 1: 'bike', ...}` — which assumed a specific ordering that wasn't actually guaranteed. It also called the motorcycle class "bike" when the folder was actually named `motorcycle`. If the ordering ever shifted, predictions would just be labeled wrong with zero warning. Now `train.py` writes the real mapping to a JSON file the moment training starts, and `predict.py` reads it back, so there's nothing left to assume.

`Adam(lr=0.0001)` doesn't even run on current TensorFlow anymore — it wants `learning_rate=` now. Small thing, but it would've broken this the second I tried to run it again.

There was a `ReduceLROnPlateau(min_lr=0.001)` sitting in the original code, except the starting learning rate was 0.0001 — lower than the supposed "minimum." So the callback could never actually do anything. Fixed it to `1e-6`.

`steps_per_epoch` and `validation_steps` were both magic numbers (`150 // batch_size`, `50 // batch_size`) that had nothing to do with how much data actually existed. I just removed them — Keras is perfectly capable of figuring out the real length of the dataset on its own.

And `test.py` used `cv2_imshow` from `google.colab.patches`, which flatly does not exist outside of Colab. Swapped it for matplotlib so `predict.py` works as a normal script too.

## 🛣️ Stuff I'd still like to do

- Actually skip corrupted images automatically instead of finding out mid-training
- Get more photos of trains specifically, that class is starving for data
- Try transfer learning and see how much of a jump it gives over training from scratch
- Add a real confusion matrix instead of just an overall accuracy number
- Maybe a tiny web demo at some point, instead of only a script/notebook

## 👨‍💻 About me

**Muhammad Bilal Butt**
GitHub: [@Bilal-Butt](https://github.com/Bilal-Butt)
Email: mics.pes@gmail.com

Built this originally as a course project, came back to fix it up properly. If you spot something wrong or you're working on something similar, feel free to reach out.

## 📄 License

MIT — do whatever you want with it.

If it was useful to you, a star on the repo is always appreciated.
