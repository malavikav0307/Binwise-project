"""
BinWise - Flask Backend
------------------------------------
Serves the single-page app and powers the AI waste-detection endpoint.

Model strategy (three tiers, tried in order):
  1. Custom model — if model/waste_classifier_model.h5 exists AND
     tensorflow is installed, it is loaded and used for real Keras
     inference against CLASS_NAMES below.
  2. ImageNet object recognition — if tensorflow is installed but no
     custom model was supplied, a pretrained MobileNetV2 (trained on
     ImageNet) is used to recognize the actual object in the photo
     (e.g. "water bottle", "beer bottle", "tin can", "carton") and that
     object label is mapped to a waste category. This is real object
     recognition, not color guessing, so it correctly tells a plastic
     bottle apart from a sheet of paper even when their color/brightness
     look similar.
  3. Heuristic fallback — if tensorflow isn't installed at all, a
     deterministic computer-vision heuristic (color + texture analysis
     with Pillow/NumPy) is used instead, so the app still runs with zero
     placeholders. This tier is the least accurate for shape-dependent
     items like bottles since it only looks at color/texture statistics.
"""

import os
import io
import uuid
import random
from datetime import datetime

import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify, url_for

# --------------------------------------------------------------------------
# App setup
# --------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_classifier_model.h5")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
IMG_SIZE = (224, 224)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

CLASS_NAMES = ["paper", "cardboard", "glass", "metal", "plastic", "trash"]

# --------------------------------------------------------------------------
# Waste knowledge base
# --------------------------------------------------------------------------

WASTE_KB = {
    "paper": {
        "points": 20,
        "recyclable": True,
        "compostable": True,
        "reuse": "Use as notepads, gift wrap, packing material, or origami. Shred it for compost bedding.",
        "disposal": "Place in the paper/recycle bin. Keep it dry and free of food residue.",
        "ewaste": False,
        "environment_score": 72,
        "carbon_saved_per_kg": 0.9,
        "recycling_value_per_kg": 6,
    },
    "cardboard": {
        "points": 30,
        "recyclable": True,
        "compostable": True,
        "reuse": "Great for storage boxes, DIY organizers, package cushioning, or garden weed barriers.",
        "disposal": "Flatten and place in the recycle bin. Remove tape and labels if possible.",
        "ewaste": False,
        "environment_score": 78,
        "carbon_saved_per_kg": 1.1,
        "recycling_value_per_kg": 8,
    },
    "glass": {
        "points": 40,
        "recyclable": True,
        "compostable": False,
        "reuse": "Reuse as storage jars, drinking glasses, candle holders, or planters.",
        "disposal": "Rinse and place in the glass recycling bin, separated by color if required locally.",
        "ewaste": False,
        "environment_score": 65,
        "carbon_saved_per_kg": 0.4,
        "recycling_value_per_kg": 3,
    },
    "metal": {
        "points": 60,
        "recyclable": True,
        "compostable": False,
        "reuse": "Repurpose cans as planters, pen holders, or organizers. Scrap metal can be sold directly.",
        "disposal": "Rinse and place in the metal recycling bin. Aluminium and steel are highly valuable to recyclers.",
        "ewaste": False,
        "environment_score": 88,
        "carbon_saved_per_kg": 2.3,
        "recycling_value_per_kg": 22,
    },
    "plastic": {
        "points": 50,
        "recyclable": True,
        "compostable": False,
        "reuse": "Reuse containers for storage, plant pots, or organizers. Check the resin code before recycling.",
        "disposal": "Rinse and place in the plastic recycling bin according to its resin identification code.",
        "ewaste": False,
        "environment_score": 55,
        "carbon_saved_per_kg": 1.5,
        "recycling_value_per_kg": 12,
    },
    "trash": {
        "points": 0,
        "recyclable": False,
        "compostable": False,
        "reuse": "This item has no practical reuse pathway and should be treated as general waste.",
        "disposal": "Dispose of in the general waste bin. Check local rules in case special handling is required.",
        "ewaste": False,
        "environment_score": 10,
        "carbon_saved_per_kg": 0.0,
        "recycling_value_per_kg": 0,
    },
}

EWASTE_INFO = (
    "E-waste (batteries, circuit boards, cables, old electronics) must never go in "
    "regular bins. Take it to a certified e-waste collection center — it contains "
    "recoverable metals but also hazardous materials like lead and mercury."
)

# In-memory store (reset on restart) so the History section has real,
# live data to render instead of hardcoded numbers.
UPLOAD_HISTORY = []

# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

_keras_model = None
_imagenet_model = None
_model_backend = "heuristic"  # one of: "keras", "imagenet", "heuristic"

# Maps ImageNet object labels (substring match, lowercase) to our waste
# categories. Keys are checked in order, so more specific terms should
# come before generic ones.
IMAGENET_KEYWORD_MAP = [
    # plastic
    ("water_bottle", "plastic"), ("pop_bottle", "plastic"), ("soda_bottle", "plastic"),
    ("plastic_bag", "plastic"), ("pill_bottle", "plastic"), ("shower_cap", "plastic"),
    # glass
    ("wine_bottle", "glass"), ("beer_bottle", "glass"), ("beer_glass", "glass"),
    ("goblet", "glass"), ("vase", "glass"), ("perfume", "glass"),
    # metal
    ("tin_can", "metal"), ("soup_bowl", "metal"), ("can_opener", "metal"),
    ("frying_pan", "metal"), ("caldron", "metal"), ("barrel", "metal"),
    ("lighter", "metal"), ("padlock", "metal"), ("nail", "metal"), ("screw", "metal"),
    # cardboard
    ("carton", "cardboard"), ("crate", "cardboard"), ("packet", "cardboard"),
    ("cardboard", "cardboard"),
    # paper
    ("envelope", "paper"), ("paper_towel", "paper"), ("book_jacket", "paper"),
    ("comic_book", "paper"), ("menu", "paper"), ("newspaper", "paper"),
    # trash / general waste
    ("plastic_bag", "trash"), ("diaper", "trash"), ("cigarette", "trash"),
    ("ashcan", "trash"), ("trash_can", "trash"), ("garbage_truck", "trash"),
]


def try_load_keras_model():
    """Attempt to load a real trained Keras model if present."""
    global _keras_model, _model_backend
    if not os.path.exists(MODEL_PATH):
        app.logger.info("No trained model found at %s.", MODEL_PATH)
        return
    try:
        import tensorflow as tf  # imported lazily; optional dependency
        _keras_model = tf.keras.models.load_model(MODEL_PATH)
        _model_backend = "keras"
        app.logger.info("Loaded trained Keras model from %s", MODEL_PATH)
    except Exception as exc:  # pragma: no cover - environment dependent
        app.logger.warning("Failed to load Keras model (%s).", exc)
        _keras_model = None


def try_load_imagenet_model():
    """
    Attempt to load a pretrained MobileNetV2 (ImageNet weights) for real
    object recognition. Only used when no custom model was loaded.
    """
    global _imagenet_model, _model_backend
    if _model_backend == "keras":
        return  # custom model already loaded, no need for ImageNet tier
    try:
        import tensorflow as tf  # imported lazily; optional dependency
        _imagenet_model = tf.keras.applications.MobileNetV2(weights="imagenet")
        _model_backend = "imagenet"
        app.logger.info("Loaded pretrained MobileNetV2 (ImageNet) for object recognition.")
    except Exception as exc:  # pragma: no cover - environment dependent
        app.logger.warning("Failed to load MobileNetV2 (%s). Falling back to heuristic classifier.", exc)
        _imagenet_model = None
        if _model_backend != "keras":
            _model_backend = "heuristic"


try_load_keras_model()
try_load_imagenet_model()

if _model_backend == "keras":
    print(f"[BinWise] Using your trained model: {MODEL_PATH}")
elif _model_backend == "imagenet":
    print("[BinWise] Using MobileNetV2 (ImageNet) real object recognition. ✅")
else:
    print(
        "[BinWise] WARNING: Running on the basic color/texture heuristic only. "
        "Results will be less accurate (e.g. bottles may be misread as paper). "
        "Run: pip install tensorflow   then restart the app for much better accuracy."
    )

# --------------------------------------------------------------------------
# Classification logic
# --------------------------------------------------------------------------

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(pil_image):
    """Resize + normalize an image to a numpy array in [0, 1]."""
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img).astype("float32") / 255.0
    return arr


def predict_with_keras(arr):
    batch = np.expand_dims(arr, axis=0)
    preds = _keras_model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx]) * 100.0
    label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "trash"
    return label, confidence


def predict_with_imagenet(pil_image):
    """
    Run the pretrained MobileNetV2 on the image, get its top ImageNet
    object predictions (e.g. "water_bottle", "tin_can"), and map the
    first recognized object that matches our keyword table to a waste
    category. Returns (label, confidence) or (None, 0.0) if nothing in
    the top predictions maps to a known category — the caller should
    fall back to the heuristic tier in that case.
    """
    import tensorflow as tf

    img = pil_image.convert("RGB").resize((224, 224))
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.expand_dims(np.asarray(img).astype("float32"), axis=0)
    )
    preds = _imagenet_model.predict(arr, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=5)[0]

    for _, object_name, score in decoded:
        object_name_lower = object_name.lower()
        for keyword, category in IMAGENET_KEYWORD_MAP:
            if keyword in object_name_lower:
                return category, float(score) * 100.0

    return None, 0.0


def predict_with_heuristic(arr, pil_image):
    """
    Deterministic computer-vision classifier used when no trained model
    is present. It analyzes color distribution, saturation, brightness,
    edge density (texture), and reflectivity/shine to score each waste
    class, mimicking the kind of visual cues (transparency/shine of glass
    and plastic, brown tone of cardboard, dull metallic tone of metal,
    matte fibrous look of paper) a real classifier would key on.

    IMPORTANT: this heuristic is a fallback only. It cannot recognize
    actual object shapes (a bottle vs. a sheet of paper), only color and
    lighting statistics — so on some photos it will still be wrong. For
    reliable results, install tensorflow so the MobileNetV2 object-
    recognition tier (predict_with_imagenet) runs instead — see README.
    """
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    brightness = float(np.mean(arr))
    r_mean, g_mean, b_mean = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))

    # Saturation via HSV
    hsv_img = pil_image.convert("HSV").resize(IMG_SIZE)
    hsv_arr = np.asarray(hsv_img).astype("float32") / 255.0
    saturation = float(np.mean(hsv_arr[:, :, 1]))

    # Crude edge density (texture) using gradient magnitude on grayscale
    gray = np.asarray(pil_image.convert("L").resize(IMG_SIZE)).astype("float32")
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float((gx.mean() + gy.mean()) / 255.0)

    # Standard deviation of brightness = a rough proxy for shine/reflectivity.
    # Matte, flat materials like paper have LOW variance; shiny/curved
    # materials like plastic bottles and glass have HIGH variance because
    # of specular highlights and reflections.
    reflectivity = float(np.std(arr))

    # Specular highlight check: a narrow strip of near-white pixels
    # surrounded by darker pixels (typical of a photographed bottle/jar
    # under a light source) — flat paper/cardboard rarely has this.
    # IMPORTANT: require a real minimum amount of overall reflectivity
    # before counting "highlights" at all — otherwise a uniformly pale
    # image (like plain paper, which is bright everywhere) gets mistaken
    # for a shiny highlight. Below 0.05 std, treat as flat/matte, no
    # highlight credit; scale up to full credit by 0.20 std.
    raw_highlight_ratio = float(np.mean(gray > 235))
    highlight_gate = max(0.0, min(1.0, (reflectivity - 0.05) / 0.15))
    highlight_ratio = raw_highlight_ratio * highlight_gate

    scores = {name: 0.0 for name in CLASS_NAMES}

    # Cardboard / paper: brownish or pale, low saturation, fibrous texture,
    # and — critically — LOW reflectivity/shine and few bright highlights.
    # A shiny object should actively be penalized here even if it's pale.
    brownish = max(0.0, (r_mean - b_mean)) + max(0.0, (r_mean - g_mean) * 0.5)
    matte_bonus = max(0.0, 0.22 - reflectivity) * 2.5  # rewards genuinely flat/matte surfaces only
    scores["cardboard"] += brownish * 3.0 + (1 - saturation) * 0.6 + edge_density * 0.4 + matte_bonus \
        - reflectivity * 1.2 - highlight_ratio * 2.0
    scores["paper"] += (1 - saturation) * 1.0 + (1 - edge_density) * 0.5 + matte_bonus \
        - reflectivity * 1.6 - highlight_ratio * 2.5

    # Glass: bright, high reflectivity, visible specular highlights, low texture
    scores["glass"] += reflectivity * 2.6 + highlight_ratio * 3.0 + brightness * 0.3 - edge_density * 0.3

    # Metal: needs BOTH low saturation AND real reflectivity/shine —
    # grayness alone (e.g. plain pale paper) should not be enough.
    grayness = 1.0 - saturation
    scores["metal"] += grayness * 0.8 + reflectivity * 2.6 + highlight_ratio * 1.5 + brightness * 0.15

    # Plastic: high saturation OR high shine (clear plastic bottles are
    # low-saturation but very reflective), bright, often printed/colorful
    scores["plastic"] += saturation * 2.0 + reflectivity * 1.8 + highlight_ratio * 1.5 + brightness * 0.3

    # Trash: dark, low saturation, high texture noise (mixed/dirty look)
    scores["trash"] += (1 - brightness) * 1.8 + edge_density * 0.5 + (1 - saturation) * 0.3

    # Softmax-style normalization into a confidence distribution
    values = np.array(list(scores.values()), dtype="float64")
    values = values - values.max()
    exp_values = np.exp(values * 3.0)
    probs = exp_values / exp_values.sum()

    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    confidence = float(probs[idx]) * 100.0

    return label, confidence


def classify_image(pil_image):
    arr = preprocess_image(pil_image)

    if _model_backend == "keras" and _keras_model is not None:
        label, confidence = predict_with_keras(arr)
        return label, round(confidence, 2)

    if _model_backend == "imagenet" and _imagenet_model is not None:
        label, confidence = predict_with_imagenet(pil_image)
        if label is not None and confidence >= 15.0:
            # Recognized a specific object with reasonable confidence —
            # trust real object recognition over color/texture guessing.
            return label, round(confidence, 2)
        # ImageNet didn't recognize a mapped object (e.g. an unfamiliar
        # shape or angle) — fall back to the heuristic tier for this
        # single image rather than guessing wrong.
        label, confidence = predict_with_heuristic(arr, pil_image)
        return label, round(confidence, 2)

    label, confidence = predict_with_heuristic(arr, pil_image)
    return label, round(confidence, 2)


def build_result(label, confidence, image_url):
    if confidence < 40.0:
        return {
            "unknown": True,
            "message": "Unable to confidently identify this item. Try a clearer, well-lit photo.",
            "confidence": confidence,
            "image_path": image_url,
        }

    info = WASTE_KB.get(label, WASTE_KB["trash"])
    estimated_kg = 0.25  # assumed average item weight for demo scoring
    carbon_saved = round(info["carbon_saved_per_kg"] * estimated_kg, 2)
    recycling_value = round(info["recycling_value_per_kg"] * estimated_kg, 2)

    result = {
        "unknown": False,
        "prediction": label,
        "confidence": confidence,
        "points": info["points"],
        "recyclable": info["recyclable"],
        "compost": "Compostable" if info["compostable"] else "Not compostable",
        "reuse": info["reuse"],
        "disposal": info["disposal"],
        "ewaste": EWASTE_INFO if label == "trash" else "Not applicable for this item.",
        "environment_score": info["environment_score"],
        "carbon_saved": carbon_saved,
        "recycling_value": recycling_value,
        "image_path": image_url,
        "model_backend": _model_backend,
    }
    return result


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def home():
    stats = {
        "total_uploads": len(UPLOAD_HISTORY),
        "total_rewards": sum(item["points"] for item in UPLOAD_HISTORY),
        "items_recycled": sum(1 for item in UPLOAD_HISTORY if item["recyclable"]),
    }
    return render_template(
        "index.html",
        stats=stats,
        history=list(reversed(UPLOAD_HISTORY))[:8],
        model_backend=_model_backend,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Please upload a jpg, jpeg, or png image."}), 400

    try:
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image.verify()
        pil_image = Image.open(io.BytesIO(image_bytes))  # reopen after verify()
    except Exception:
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    pil_image.convert("RGB").save(filepath)

    image_url = url_for("static", filename=f"uploads/{filename}")

    label, confidence = classify_image(pil_image)
    result = build_result(label, confidence, image_url)

    if not result["unknown"]:
        UPLOAD_HISTORY.append({
            "id": len(UPLOAD_HISTORY) + 1,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "points": result["points"],
            "recyclable": result["recyclable"],
            "carbon_saved": result["carbon_saved"],
            "image_path": image_url,
            "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        })

    return jsonify(result)


@app.route("/dashboard-data")
def dashboard_data():
    """JSON endpoint the history table polls after each new upload."""
    return jsonify({
        "history": list(reversed(UPLOAD_HISTORY))[:8],
    })


if __name__ == "__main__":
    app.run(debug=True)