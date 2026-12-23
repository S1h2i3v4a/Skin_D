import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = "/content/dataset"

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "test_images")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(TEST_IMAGES_DIR, exist_ok=True)

MODEL_NAME = "skin_model.keras"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

# CHANGED: 224x224 -> 260x260 for finer lesion border & pigment details
IMAGE_SIZE = (260, 260)
IMAGE_CHANNELS = 3

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TOP_PREDICTIONS = 3
CONFIDENCE_THRESHOLD = 0.50
HEALTHY_THRESHOLD = 85.0
QUALITY_GATE_THRESHOLD = 40.0
