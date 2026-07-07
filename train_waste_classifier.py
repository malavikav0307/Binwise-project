# ==========================================================================
# Train a REAL waste_classifier_model.h5 for the Smart Trash to Cash app
# ==========================================================================
#
# HOW TO USE (Google Colab — free GPU, ~15-20 minutes total):
#   1. Go to https://colab.research.google.com -> New Notebook
#   2. Runtime -> Change runtime type -> select "T4 GPU" -> Save
#   3. Copy this ENTIRE file into one Colab cell (or a few cells) and run it
#      top to bottom (Runtime -> Run all).
#   4. At the end it will download "waste_classifier_model.h5" straight to
#      your computer automatically.
#   5. Put that file into your project at:  model/waste_classifier_model.h5
#      (create the "model" folder if it doesn't exist yet)
#   6. Restart your Flask app (python app.py). The terminal should now show:
#         [Smart Trash to Cash] Using your trained model: .../waste_classifier_model.h5
#      That's it — the app now uses your real trained model automatically,
#      the code in app.py already checks for this file, nothing else to edit.
#
# WHAT DATASET THIS USES:
#   TrashNet / "Garbage Classification" dataset (Kaggle), ~2,500 real photos
#   across exactly the 6 categories this app uses: cardboard, glass, metal,
#   paper, plastic, trash. We download it straight from Kaggle using
#   kagglehub (no manual download/upload needed).
#
# WHAT THIS SCRIPT DOES:
#   Transfer learning on top of MobileNetV2 (pretrained on ImageNet) — this
#   gives good accuracy even with a small dataset like TrashNet, and trains
#   in a few minutes on a free Colab GPU instead of hours from scratch.
# ==========================================================================

# --- Step 1: Install/download dependencies -------------------------------
!pip install -q kagglehub tensorflow

import os
import shutil
import kagglehub
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- Step 2: Download the dataset -----------------------------------------
print("Downloading dataset from Kaggle...")
dataset_path = kagglehub.dataset_download("asdasdasasdas/garbage-classification")
print("Dataset downloaded to:", dataset_path)

# The Kaggle dataset nests folders; find the directory that actually
# contains the 6 class subfolders (cardboard/glass/metal/paper/plastic/trash).
def find_data_dir(root):
    expected = {"cardboard", "glass", "metal", "paper", "plastic", "trash"}
    for dirpath, dirnames, _ in os.walk(root):
        if expected.issubset(set(d.lower() for d in dirnames)):
            return dirpath
    raise FileNotFoundError("Could not locate the 6 class folders in the downloaded dataset.")

data_dir = find_data_dir(dataset_path)
print("Using data directory:", data_dir)

# --- Step 3: Build train/validation datasets -------------------------------
# CRITICAL: class_names is passed explicitly here so the label order
# EXACTLY matches CLASS_NAMES in app.py: ["paper", "cardboard", "glass",
# "metal", "plastic", "trash"]. This guarantees the trained model's output
# indices line up correctly with the Flask app — do not change this order.
CLASS_NAMES = ["paper", "cardboard", "glass", "metal", "plastic", "trash"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    labels="inferred",
    label_mode="categorical",
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    labels="inferred",
    label_mode="categorical",
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

print("Class order (must match app.py CLASS_NAMES):", CLASS_NAMES)

# --- Step 4: Data augmentation (helps a lot with a small dataset) ---------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
])

def preprocess(images, labels):
    images = preprocess_input(images)
    return images, labels

train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))
train_ds = train_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)

# --- Step 5: Build the model (MobileNetV2 transfer learning) --------------
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base_model.trainable = False  # freeze the pretrained backbone first

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# --- Step 6: Train (frozen backbone, fast) ---------------------------------
print("\n--- Phase 1: training the classification head ---")
history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# --- Step 7: Fine-tune (unfreeze top layers of the backbone for better accuracy) ---
print("\n--- Phase 2: fine-tuning the backbone ---")
base_model.trainable = True
# Only unfreeze the last ~30 layers, keep early layers frozen
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # much lower LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(train_ds, validation_data=val_ds, epochs=8)

# --- Step 8: Evaluate ------------------------------------------------------
loss, accuracy = model.evaluate(val_ds)
print(f"\nFinal validation accuracy: {accuracy*100:.2f}%")

# --- Step 9: Save and download ---------------------------------------------
MODEL_FILENAME = "waste_classifier_model.h5"
model.save(MODEL_FILENAME)
print(f"\nSaved model to {MODEL_FILENAME}")

# Auto-download the file in Colab
try:
    from google.colab import files
    files.download(MODEL_FILENAME)
    print("Download started — check your browser downloads folder.")
except ImportError:
    print("Not running in Colab — find the file at:", os.path.abspath(MODEL_FILENAME))

print("""
==========================================================================
DONE! Next steps:
1. Move the downloaded 'waste_classifier_model.h5' into your project at:
       smart-trash-to-cash/model/waste_classifier_model.h5
2. Restart your Flask app:  python app.py
3. Look for this line in the terminal to confirm it worked:
       [Smart Trash to Cash] Using your trained model: .../waste_classifier_model.h5
==========================================================================
""")
