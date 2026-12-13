"""
predict.py: fungsi prediksi siap pakai untuk web app deteksi penyakit daun singkong.
Taruh satu folder dengan model.keras, class_names.json, inference_config.json.
"""
import tensorflow as tf
import numpy as np
import json
import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_model = None
_class_names = None
_config = None

def load_resources():
    global _model, _class_names, _config
    if _model is None:
        _model = tf.keras.models.load_model(os.path.join(_DIR, "model.keras"))
        _class_names = json.load(open(os.path.join(_DIR, "class_names.json")))
        _config = json.load(open(os.path.join(_DIR, "inference_config.json")))
    return _model, _class_names, _config

def predict(image):
    """image: array RGB (H, W, 3), piksel 0-255. Return (kelas, confidence, semua_probabilitas)."""
    model, class_names, config = load_resources()
    img_size = config["img_size"]
    tau = config["tau"]
    healthy_idx = class_names.index(config["healthy_class"])

    img = tf.image.resize(image, [img_size, img_size])
    img = tf.cast(img, tf.float32)[None, ...]
    probs = model(img, training=False).numpy()[0]

    pred = int(np.argmax(probs))
    if pred == healthy_idx and probs[healthy_idx] < tau:
        not_healthy = [i for i in range(len(class_names)) if i != healthy_idx]
        pred = not_healthy[int(np.argmax(probs[not_healthy]))]

    all_probs = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    return class_names[pred], float(probs[pred]), all_probs
