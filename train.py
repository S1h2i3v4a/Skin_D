import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import mixed_precision
from tensorflow.keras.layers import (
    RandomFlip, RandomRotation, RandomZoom, RandomContrast
)
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from config import (
    DATASET_DIR, REPORTS_DIR, MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE
)
from model import build_model, configure_fine_tuning

# 1. Mixed Precision ON (T4 GPU Tensor Cores -> 2x-3x faster + half VRAM)
mixed_precision.set_global_policy("mixed_float16")

BATCH_SIZE = 32
HEAD_EPOCHS = 6
FINE_TUNE_EPOCHS = 18
SEED = 42
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2. Load Class Names
with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)
NUM_CLASSES = len(CLASS_NAMES)
print(f"[INFO] Fast Training EfficientNetV2S ({IMAGE_SIZE}) for {NUM_CLASSES} classes: {CLASS_NAMES}")

TRAIN_PATH = os.path.join(DATASET_DIR, "train")
VAL_PATH = os.path.join(DATASET_DIR, "val")
TEST_PATH = os.path.join(DATASET_DIR, "test")

for name, p in [("Train", TRAIN_PATH), ("Val", VAL_PATH), ("Test", TEST_PATH)]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"{name} folder missing: {p}. Run prepare_dataset.py first.")

# 3. Fast C++ tf.data Loaders
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH, labels="inferred", label_mode="categorical",
    class_names=CLASS_NAMES, image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE, shuffle=True, seed=SEED
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_PATH, labels="inferred", label_mode="categorical",
    class_names=CLASS_NAMES, image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE, shuffle=False
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH, labels="inferred", label_mode="categorical",
    class_names=CLASS_NAMES, image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE, shuffle=False
)

# 4. GPU-Accelerated Augmentation
data_augmentation = tf.keras.Sequential([
    RandomFlip("horizontal_and_vertical"),
    RandomRotation(0.125),      # ~45 deg
    RandomZoom(0.25),
    RandomContrast(0.15),
], name="gpu_augmentation")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = (
    train_ds
    .map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds_prefetched = test_ds.prefetch(AUTOTUNE)

# 5. Fast Smoothed Class Weights
train_labels = []
for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(TRAIN_PATH, cls)
    n = sum(1 for _, _, files in os.walk(cls_dir) for fn in files if fn.lower().endswith(VALID_EXT))
    train_labels.extend([idx] * n)

if not train_labels:
    raise RuntimeError("Train dataset has 0 images! Run prepare_dataset.py first.")

raw_weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=np.array(train_labels))
smoothed_weights = np.sqrt(raw_weights)
class_weight_dict = dict(enumerate(smoothed_weights))
print("[INFO] Smoothed Class Weights:", {CLASS_NAMES[k]: round(float(v), 3) for k, v in class_weight_dict.items()})

# 6. Build Model
model, base_model = build_model(num_classes=NUM_CLASSES, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
loss_fn = CategoricalCrossentropy(label_smoothing=0.05)

# 7. Stage 1: Head Training
print("\n=== STAGE 1: TRAINING HEAD ===")
model.compile(
    optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-4),
    loss=loss_fn,
    metrics=["accuracy"]
)
cb1 = [
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, mode="min", verbose=1),
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]
h1 = model.fit(train_ds, epochs=HEAD_EPOCHS, validation_data=val_ds, class_weight=class_weight_dict, callbacks=cb1)

# 8. Stage 2: Fine-Tuning Top 60% (freeze_ratio=0.40)
print("\n=== STAGE 2: FINE-TUNING ===")
model = configure_fine_tuning(model, base_model, freeze_ratio=0.40)
model.compile(
    optimizer=AdamW(learning_rate=5e-5, weight_decay=1e-4),
    loss=loss_fn,
    metrics=["accuracy"]
)
cb2 = [
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, mode="min", verbose=1),
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]
h2 = model.fit(train_ds, epochs=FINE_TUNE_EPOCHS, validation_data=val_ds, class_weight=class_weight_dict, callbacks=cb2)

# 9. Plot Curves
history_full = {k: h1.history.get(k, []) + h2.history.get(k, []) for k in h1.history.keys()}
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history_full["accuracy"], label="Train Acc")
plt.plot(history_full["val_accuracy"], label="Val Acc")
plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history_full["loss"], label="Train Loss")
plt.plot(history_full["val_loss"], label="Val Loss")
plt.title("Loss"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "training_curves.png"))
plt.close()

# 10. Evaluate with 4x TTA
print("\n=== EVALUATING BEST MODEL (4x TTA) ===")
best_model = tf.keras.models.load_model(MODEL_PATH)
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds], axis=0)

p1 = best_model.predict(test_ds_prefetched, verbose=1)
p2 = best_model.predict(test_ds.map(lambda x, y: (tf.image.flip_left_right(x), y)).prefetch(AUTOTUNE), verbose=0)
p3 = best_model.predict(test_ds.map(lambda x, y: (tf.image.flip_up_down(x), y)).prefetch(AUTOTUNE), verbose=0)
p4 = best_model.predict(test_ds.map(lambda x, y: (tf.image.flip_up_down(tf.image.flip_left_right(x)), y)).prefetch(AUTOTUNE), verbose=0)

predictions = (p1 + p2 + p3 + p4) / 4.0
y_pred = np.argmax(predictions, axis=1)
test_acc = float(np.mean(y_pred == y_true))
print(f"\n4x TTA Test Accuracy: {test_acc * 100:.2f}%")

# 11. Confusion Matrix & Report
cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)
print("\nClassification Report:\n", report)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix (4x TTA)")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"))
plt.close()

per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
with open(os.path.join(REPORTS_DIR, "training_report.txt"), "w") as f:
    f.write(f"4x TTA Test Accuracy: {test_acc * 100:.2f}%\n\n")
    f.write(report + "\n\nPER-CLASS ACCURACY:\n")
    for name, acc in zip(CLASS_NAMES, per_class_acc):
        f.write(f"{name:<12}: {acc * 100:.2f}%\n")

print("[SUCCESS] Fast training & evaluation completed!")
