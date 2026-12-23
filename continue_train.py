import os
import json
import shutil
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import mixed_precision
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from config import (
    DATASET_DIR, REPORTS_DIR, MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE
)

mixed_precision.set_global_policy("mixed_float16")

BATCH_SIZE = 32
REMAINING_EPOCHS = 14
SEED = 42
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

np.random.seed(SEED)
tf.random.set_seed(SEED)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")

backup_path = MODEL_PATH + ".bak.keras"
shutil.copy2(MODEL_PATH, backup_path)
print(f"[INFO] Backup saved at: {backup_path}")

with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)
NUM_CLASSES = len(CLASS_NAMES)

TRAIN_PATH = os.path.join(DATASET_DIR, "train")
VAL_PATH = os.path.join(DATASET_DIR, "val")
TEST_PATH = os.path.join(DATASET_DIR, "test")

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

def fast_augment(x, y):
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.random_brightness(x, max_delta=25.0)
    x = tf.image.random_contrast(x, lower=0.85, upper=1.15)
    x = tf.clip_by_value(x, 0.0, 255.0)
    return x, y

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(fast_augment, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds_prefetched = test_ds.prefetch(AUTOTUNE)

train_labels = []
for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(TRAIN_PATH, cls)
    n = sum(1 for _, _, files in os.walk(cls_dir) for fn in files if fn.lower().endswith(VALID_EXT))
    train_labels.extend([idx] * n)

raw_weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=np.array(train_labels))
class_weight_dict = dict(enumerate(np.sqrt(raw_weights)))

print(f"[INFO] Loading saved model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

backbone_end = len(model.layers)
for i, layer in enumerate(model.layers):
    if layer.name == "head_global_pool":
        backbone_end = i
        break

freeze_until = int(backbone_end * 0.40)
for i, layer in enumerate(model.layers):
    if i < freeze_until:
        layer.trainable = False
    elif i < backbone_end and isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

loss_fn = CategoricalCrossentropy(label_smoothing=0.05)
model.compile(
    optimizer=AdamW(learning_rate=3e-5, weight_decay=1e-4),
    loss=loss_fn,
    metrics=["accuracy"]
)

base_val_loss, base_val_acc = model.evaluate(val_ds, verbose=0)
print(f"[INFO] Baseline Saved Model -> Val Loss: {base_val_loss:.4f} | Val Acc: {base_val_acc*100:.2f}%")

callbacks = [
    ModelCheckpoint(
        MODEL_PATH, monitor="val_loss", save_best_only=True,
        mode="min", initial_value_threshold=base_val_loss, verbose=1
    ),
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]

print("\n=== RESUMING STAGE 2 FINE-TUNING ===")
model.fit(
    train_ds,
    epochs=REMAINING_EPOCHS,
    validation_data=val_ds,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

print("\n=== EVALUATING FINAL MODEL (4x TTA) ===")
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

print("[SUCCESS] Stage 2 resume completed & reports updated!")
