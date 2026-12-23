import os
import numpy as np
from PIL import Image
from config import IMAGE_SIZE


def preprocess_image(image_path):
    """
    Image ko EfficientNetB0 ke input format (1, 224, 224, 3) mein convert karta hai.
    Note: Pixel values 0-255 range mein hi rakhi jati hain (/255.0 nahi karte).
    """
    if not image_path or not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        img.load()
        img = img.convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        image_array = np.asarray(img, dtype=np.float32)

    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError(f"Invalid image shape: {image_array.shape}. Expected (H, W, 3).")

    if not np.isfinite(image_array).all():
        raise ValueError("Image contains invalid pixel values (NaN/Inf).")

    # Batch dimension add karna: (224, 224, 3) -> (1, 224, 224, 3)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def validate_image_array(image_array):
    """Model ko bhejne se pehle processed 4D array ko verify karta hai."""
    expected_shape = (1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    if not isinstance(image_array, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image_array.shape != expected_shape:
        raise ValueError(f"Expected {expected_shape}, got {image_array.shape}")
    if np.min(image_array) < 0 or np.max(image_array) > 255:
        raise ValueError("Pixel values must be in 0-255 range.")
    return True
