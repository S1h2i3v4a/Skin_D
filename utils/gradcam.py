import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from config import IMAGE_SIZE
from utils.preprocess import preprocess_image


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        if hasattr(layer, "layers"):
            for nested in reversed(layer.layers):
                if isinstance(nested, tf.keras.layers.Conv2D):
                    return nested.name
    return "top_conv"


def generate_gradcam(model, image_array, class_index=None, overlay_alpha=0.4):
    target_h, target_w = IMAGE_SIZE[0], IMAGE_SIZE[1]

    try:
        last_conv_layer_name = find_last_conv_layer(model)

        base_layer = None
        for layer in model.layers:
            if hasattr(layer, "layers") and len(layer.layers) > 10:
                base_layer = layer
                break

        if base_layer is not None:
            grad_model = tf.keras.models.Model(
                inputs=model.inputs,
                outputs=[base_layer.get_layer(last_conv_layer_name).output, model.output]
            )
        else:
            grad_model = tf.keras.models.Model(
                inputs=model.inputs,
                outputs=[model.get_layer(last_conv_layer_name).output, model.output]
            )

        input_tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_tensor)
            predictions_fp32 = tf.cast(predictions, tf.float32)

            if class_index is None:
                class_index = int(tf.argmax(predictions_fp32[0]))
            loss = predictions_fp32[:, class_index]

        # Gradient lene ke BAAD float32 mein cast karein
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            raise RuntimeError("Grad-CAM gradients returned None.")

        grads = tf.cast(grads, tf.float32)
        conv_outputs = tf.cast(conv_outputs, tf.float32)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        heatmap = heatmap.numpy()

        heatmap = cv2.resize(heatmap, (target_w, target_h))
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        orig_img = np.uint8(np.clip(np.squeeze(image_array), 0, 255))
        orig_img_bgr = cv2.cvtColor(orig_img, cv2.COLOR_RGB2BGR)

        overlay_bgr = cv2.addWeighted(
            orig_img_bgr, 1.0 - overlay_alpha,
            heatmap_colored, overlay_alpha,
            0
        )
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        return overlay_rgb

    except Exception as e:
        print(f"[GRAD-CAM WARNING] {e}")
        return np.uint8(np.clip(np.squeeze(image_array), 0, 255))


def save_gradcam_image(model, image_path, output_path, class_index=None):
    image_array = preprocess_image(image_path)
    overlay_rgb = generate_gradcam(model, image_array, class_index=class_index)
    Image.fromarray(overlay_rgb).save(output_path)
    return output_path
