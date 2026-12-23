import os
import json
import time
import numpy as np
import tensorflow as tf
from PIL import Image

from config import (
    MODEL_PATH, CLASS_NAMES_PATH, REPORTS_DIR,
    CONFIDENCE_THRESHOLD, HEALTHY_THRESHOLD, TOP_PREDICTIONS
)
from dataset_config import (
    CLASS_DISPLAY_NAMES, CLASS_DESCRIPTIONS, CLASS_SYMPTOMS,
    CLASS_PRECAUTIONS, CLASS_RISK_LEVEL, CLASS_CATEGORY,
    CATEGORY_DISPLAY_NAMES, STATUS_HEALTHY, STATUS_DISEASE,
    STATUS_INVALID, STATUS_UNCERTAIN,
    HEALTHY_CLASSES, get_risk_percentage
)
from utils.preprocess import preprocess_image
from utils.image_validator import validate_skin_image
from utils.gradcam import save_gradcam_image


def is_likely_skin_or_dermoscopy(image_path):
    """
    Local multi-strategy detector:
    1. Rejects digital UI screenshots / white documents (pure white + flat UI regions)
    2. Checks RGB skin tones, HSV skin hues, dark/pigmented lesions & dermoscopy vignette
    """
    try:
        with Image.open(image_path) as img:
            small = img.convert("RGB").resize((100, 100))
            arr = np.asarray(small, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

            # A. Screenshot / Document / UI Gate
            pure_white_ratio = float(np.mean((r > 242) & (g > 242) & (b > 242)))
            center_arr = arr[15:85, 15:85, :]
            horiz_diff = np.max(np.abs(center_arr[:, 1:, :] - center_arr[:, :-1, :]), axis=2)
            flat_ui_ratio = float(np.mean(horiz_diff <= 1.0))

            if pure_white_ratio > 0.35 or (flat_ui_ratio > 0.60 and pure_white_ratio > 0.12):
                desc = f"screenshot_or_ui(white={pure_white_ratio:.2f}, flat={flat_ui_ratio:.2f})"
                return False, 0.0, desc

            # B. RGB Skin Color Model
            rgb_skin = (
                (r > 50) & (g > 30) & (b > 15) &
                (r > g) & (r > b) &
                (np.abs(r - g) > 10) & ((r - b) > 15)
            )

            # C. HSV Skin Color Model
            r_f, g_f, b_f = r / 255.0, g / 255.0, b / 255.0
            cmax = np.maximum(np.maximum(r_f, g_f), b_f)
            cmin = np.minimum(np.minimum(r_f, g_f), b_f)
            delta = cmax - cmin + 1e-7

            hue = np.zeros_like(cmax)
            mask_r = (cmax == r_f) & (delta > 1e-6)
            mask_g = (cmax == g_f) & (delta > 1e-6) & ~mask_r
            mask_b = ~mask_r & ~mask_g & (delta > 1e-6)
            hue[mask_r] = 60.0 * (((g_f[mask_r] - b_f[mask_r]) / delta[mask_r]) % 6)
            hue[mask_g] = 60.0 * (((b_f[mask_g] - r_f[mask_g]) / delta[mask_g]) + 2)
            hue[mask_b] = 60.0 * (((r_f[mask_b] - g_f[mask_b]) / delta[mask_b]) + 4)

            with np.errstate(divide="ignore", invalid="ignore"):
                sat = np.where(cmax > 1e-6, delta / cmax, 0.0)
            val = cmax

            hue_ok = ((hue >= 0) & (hue <= 35)) | ((hue >= 335) & (hue <= 360))
            hsv_skin = hue_ok & (sat >= 0.12) & (sat <= 0.75) & (val >= 0.18) & (val <= 0.96)

            # D. Dark Skin / Pigmented Lesion Detection
            dark_skin = (
                (r > 25) & (g > 15) & (b > 8) & (r >= g) & (r > b) &
                hue_ok & (sat >= 0.10) & (sat <= 0.80) & (val >= 0.10) & (val <= 0.40)
            )

            # E. Dermoscopy Center vs Border Analysis
            center_skin_ratio = float(np.mean(rgb_skin[25:75, 25:75] | hsv_skin[25:75, 25:75]))
            border_pixels = np.concatenate([
                arr[0:12, :, :].reshape(-1, 3), arr[88:, :, :].reshape(-1, 3),
                arr[:, 0:12, :].reshape(-1, 3), arr[:, 88:, :].reshape(-1, 3),
            ], axis=0)
            is_dermoscopy = (float(np.mean(border_pixels)) < 85.0) and (center_skin_ratio >= 0.15)

            total_skin_ratio = float(np.mean(rgb_skin | hsv_skin | dark_skin))
            is_skin = (total_skin_ratio >= 0.15) or is_dermoscopy or (center_skin_ratio >= 0.20)
            desc = f"skin_ratio={total_skin_ratio:.2f}, center={center_skin_ratio:.2f}, dermo={is_dermoscopy}"
            return is_skin, total_skin_ratio, desc

    except Exception as e:
        return False, 0.0, f"Error: {e}"


class SkinAnalysisPipeline:
    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(class_names_path):
            raise FileNotFoundError(f"Class names not found: {class_names_path}")

        self.model = tf.keras.models.load_model(model_path, compile=False)
        with open(class_names_path, "r") as f:
            self.class_names = json.load(f)

    def _validate_image(self, image_path):
        if not os.path.exists(image_path):
            return False, "Image file does not exist."
        valid_ext = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        if os.path.splitext(image_path)[1].lower() not in valid_ext:
            return False, "Unsupported image extension."
        try:
            with Image.open(image_path) as img:
                img.verify()
            with Image.open(image_path) as img:
                w, h = img.size
                if w < 30 or h < 30:
                    return False, f"Image too small ({w}x{h})."
            return True, ""
        except Exception as e:
            return False, f"Corrupt image: {e}"

    def _classify_tta(self, image_path):
        img = preprocess_image(image_path)  # (1, 260, 260, 3)

        # 4x TTA batch: Original, Horizontal Flip, Vertical Flip, Both Flips
        img_h = np.flip(img, axis=2)
        img_v = np.flip(img, axis=1)
        img_hv = np.flip(img_h, axis=1)
        tta_batch = np.concatenate([img, img_h, img_v, img_hv], axis=0)

        preds = self.model.predict(tta_batch, verbose=0)
        avg_probs = np.mean(preds, axis=0).astype(np.float32)

        if np.min(avg_probs) < 0 or not np.isclose(np.sum(avg_probs), 1.0, atol=0.05):
            avg_probs = tf.nn.softmax(avg_probs).numpy()
        avg_probs = avg_probs / np.sum(avg_probs)

        sorted_idx = np.argsort(avg_probs)[::-1]
        top_preds = []
        for idx in sorted_idx[:TOP_PREDICTIONS]:
            cid = self.class_names[int(idx)]
            top_preds.append({
                "class": cid,
                "name": CLASS_DISPLAY_NAMES.get(cid, cid),
                "confidence": round(float(avg_probs[int(idx)] * 100.0), 2)
            })

        top_idx = int(sorted_idx[0])
        return {
            "top_index": top_idx,
            "top_class_id": self.class_names[top_idx],
            "top_confidence": round(float(avg_probs[top_idx] * 100.0), 2),
            "top_predictions": top_preds
        }

    def _estimate_stage(self, condition, confidence):
        if condition in HEALTHY_CLASSES:
            return "Normal / No Lesion"
        if condition in ["mel", "bcc", "akiec"]:
            if confidence >= 85.0:
                return "High Confidence — Immediate Dermatological Evaluation Advised"
            elif confidence >= 60.0:
                return "Moderate Confidence — Professional Screening Advised"
            return "Early / Monitoring Required"
        return "Benign / Non-Cancerous Condition"

    def _build_result(self, status, condition=None, confidence=0.0, top_predictions=None,
                      quality=None, skin_desc="", message="", gradcam_path=None):
        disclaimer = (
            "Educational AI project only — NOT a medical diagnosis. "
            "Consult a qualified dermatologist."
        )
        res = {
            "status": status,
            "message": message,
            "condition": condition,
            "condition_display": CLASS_DISPLAY_NAMES.get(condition, "Unknown") if condition else None,
            "confidence": round(confidence, 2),
            "top_predictions": top_predictions or [],
            "quality": quality or {},
            "skin_check": skin_desc,
            "gradcam_path": gradcam_path,
            "medical_disclaimer": disclaimer,
        }

        if condition and condition in CLASS_DISPLAY_NAMES:
            risk_level = CLASS_RISK_LEVEL.get(condition, "unknown")
            cat_id = CLASS_CATEGORY.get(condition, "other")
            res["risk_level"] = risk_level
            res["risk_percentage"] = round(get_risk_percentage(condition, confidence), 2)
            res["category"] = CATEGORY_DISPLAY_NAMES.get(cat_id, "Other")
            res["stage"] = self._estimate_stage(condition, confidence)
            res["description"] = CLASS_DESCRIPTIONS.get(condition, "")
            res["symptoms"] = CLASS_SYMPTOMS.get(condition, "")
            res["precautions"] = CLASS_PRECAUTIONS.get(condition, "")
        else:
            res.update({
                "risk_level": "none", "risk_percentage": 0.0,
                "category": "N/A", "stage": "N/A",
                "description": "", "symptoms": "", "precautions": ""
            })
        return res

    def analyze(self, image_path, save_gradcam=True):
        start = time.time()

        # Stage 1: File & Corruption Validation
        ok, err = self._validate_image(image_path)
        if not ok:
            res = self._build_result(STATUS_INVALID, message=f"Invalid image: {err}")
            res["analysis_time"] = f"{time.time() - start:.2f}s"
            return res

        # Stage 2: Technical Quality Check
        quality = validate_skin_image(image_path)

        # Stage 3: Human Skin & Screenshot Hard Gate
        is_skin, _, skin_desc = is_likely_skin_or_dermoscopy(image_path)
        if not is_skin:
            res = self._build_result(
                STATUS_INVALID,
                quality=quality,
                skin_desc=f"REJECTED ({skin_desc})",
                message="Invalid Input: Image does not appear to be human skin (e.g. screenshot, object, or non-skin)."
            )
            res["analysis_time"] = f"{time.time() - start:.2f}s"
            return res

        # Stage 4: 4x TTA Classification
        info = self._classify_tta(image_path)
        top_class = info["top_class_id"]
        top_conf = info["top_confidence"]
        top_preds = info["top_predictions"]
        top_idx = info["top_index"]

        # Stage 5: Grad-CAM Heatmap
        gradcam_path = None
        if save_gradcam:
            out_name = f"gradcam_{os.path.splitext(os.path.basename(image_path))[0]}.png"
            gradcam_path = os.path.join(REPORTS_DIR, out_name)
            save_gradcam_image(self.model, image_path, gradcam_path, class_index=top_idx)

        # Stage 6: Thresholding & Final Categorization
        disease_thresh = CONFIDENCE_THRESHOLD * 100.0 if CONFIDENCE_THRESHOLD <= 1.0 else CONFIDENCE_THRESHOLD

        if top_class in HEALTHY_CLASSES:
            if top_conf >= HEALTHY_THRESHOLD:
                status = STATUS_HEALTHY
                msg = "Healthy skin detected. No skin disease identified."
            else:
                status = STATUS_UNCERTAIN
                msg = f"Low confidence ({top_conf:.1f}%) for Healthy Skin — possible skin abnormality or unclear photo."
        elif top_conf >= disease_thresh:
            status = STATUS_DISEASE
            msg = f"Detected: {CLASS_DISPLAY_NAMES.get(top_class, top_class)}."
        else:
            status = STATUS_UNCERTAIN
            msg = f"Possible {CLASS_DISPLAY_NAMES.get(top_class, top_class)} ({top_conf:.1f}%), but confidence is below threshold."

        res = self._build_result(
            status=status, condition=top_class, confidence=top_conf,
            top_predictions=top_preds, quality=quality,
            skin_desc=f"ACCEPTED ({skin_desc})", message=msg,
            gradcam_path=gradcam_path
        )
        res["analysis_time"] = f"{time.time() - start:.2f}s"
        return res
