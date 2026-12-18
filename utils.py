"""Model loading, preprocessing, prediction, validation and Grad-CAM helpers for PneumoScan."""
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
# Must match the training generator's class_indices (alphabetical folder names).
CLASS_NAMES = ["lung_cancer", "normal", "pneumonia", "tuberculosis"]
LAST_CONV_LAYER = "conv5_block16_concat"
MODEL_PATH = Path(__file__).parent / "model.keras"


# ---------------------------------------------------------------- model
def load_trained_model():
    """Load the trained model. compile=False skips the optimizer/loss (not needed for inference)."""
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def build_grad_model(model, layer_name=LAST_CONV_LAYER):
    """Sub-model returning (last conv feature maps, predictions). Build once and reuse."""
    return tf.keras.models.Model(
        model.inputs, [model.get_layer(layer_name).output, model.output]
    )


# ---------------------------------------------------------- preprocessing
def preprocess_image(pil_image):
    """PIL image -> (1, 224, 224, 3) float array in [0, 1].

    Nearest-neighbour resizing matches Keras' load_img / flow_from_directory
    defaults, so inference sees the same pixels the model was trained on.
    """
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_class(model, img_array):
    probs = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]), probs


# ------------------------------------------------------------- validation
COLOUR_PIXEL_LIMIT = 0.05  # reject if more than 5% of pixels are clearly coloured


def colour_fraction(rgb, sat_thresh=45):
    """Fraction of pixels with visible colour. X-rays are ~0; photos are usually far higher.

    Uses a per-pixel saturation test instead of a global average, so a photo with a
    grey background and a coloured face can't slip through.
    """
    small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    return float(np.mean((hsv[..., 1] > sat_thresh) & (hsv[..., 2] > 40)))


FACE_MODEL_PATH = Path(__file__).parent / "face_detection_yunet_2023mar.onnx"
FACE_SCORE_MIN = 0.80      # YuNet confidence needed to count as a face
FACE_SIZE_MIN = 0.06       # face width must be at least 6% of the image's short side


def has_face(rgb):
    """True if a face is found, using OpenCV's YuNet detector.

    YuNet is far more reliable than Haar cascades and does not depend on cascade
    files bundled with OpenCV (newer OpenCV wheels no longer include them).
    Runs on the original image (max side 640), not a 224px thumbnail.
    """
    if not FACE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {FACE_MODEL_PATH.name}. Keep it next to utils.py (it is part of the repo)."
        )
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    if scale < 1:
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    detector = cv2.FaceDetectorYN.create(
        str(FACE_MODEL_PATH), "", (w, h), score_threshold=FACE_SCORE_MIN, nms_threshold=0.3, top_k=50
    )
    _, faces = detector.detect(bgr)
    if faces is None:
        return False
    # each row: x, y, w, h, 10 landmark values, score
    return any(f[2] >= FACE_SIZE_MIN * min(h, w) for f in faces)


def is_valid_xray(pil_image):
    """Sanity checks on the ORIGINAL uploaded image. Returns (ok, reason).

    Heuristics only: they reject obvious non-X-rays (photos, selfies, screenshots,
    blank images) but cannot prove an image is a chest X-ray.
    """
    rgb = np.asarray(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]
    if min(h, w) < 100:
        return False, "The image is too small to be a usable X-ray."

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if not 25 <= float(np.mean(gray)) <= 240:
        return False, "The image is almost completely black or white."
    if float(np.mean(gray > 235)) > 0.35:
        return False, "The image looks like a document or screenshot, not an X-ray."
    if colour_fraction(rgb) > COLOUR_PIXEL_LIMIT:
        return False, "The image contains colour. Chest X-rays are grayscale."
    if has_face(rgb):
        return False, "A face was detected. This looks like a photo, not a chest X-ray."

    small = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 100, 200)
    if np.count_nonzero(edges) / small.size > 0.25:
        return False, "The image has far more fine detail than a typical X-ray."
    return True, ""


# --------------------------------------------------------------- Grad-CAM
def compute_gradcam(grad_model, img_array, class_index, blur_ksize=11):
    """Return a (224, 224) float32 heatmap in [0, 1] for the given class."""
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array, training=False)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        score = preds[:, class_index]

    grads = tape.gradient(score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))  # one weight per channel
    heat = tf.reduce_sum(conv_out[0] * pooled, axis=-1).numpy()

    heat = np.maximum(heat, 0)
    peak = heat.max()
    if peak > 0:
        heat = heat / peak
    heat = cv2.resize(heat.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    if blur_ksize and blur_ksize >= 3:
        heat = cv2.GaussianBlur(heat, (blur_ksize, blur_ksize), 0)
    return np.clip(heat, 0, 1).astype(np.float32)


def overlay_heatmap(gray_u8, heat, alpha=0.4):
    """Blend a JET-coloured heatmap over a grayscale uint8 image. Returns RGB uint8."""
    h, w = gray_u8.shape
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype("uint8"), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 1 - alpha, colored, alpha, 0)
