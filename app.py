from flask import Flask
from flask import render_template
from flask import request
from flask import jsonify

import os
import traceback

from werkzeug.utils import secure_filename

from predict import run_inference

app = Flask(__name__)

# =========================
# BASE DIRECTORY
# =========================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# =========================
# STATIC FOLDERS
# =========================

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)

RESULTS_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "results"
)

# CREATE FOLDERS

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)

# CONFIG

app.config[
    "UPLOAD_FOLDER"
] = UPLOAD_FOLDER

# =========================
# HOME
# =========================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )

# =========================
# DETECT
# =========================

@app.route("/detect")
def detect():

    return render_template(
        "detect.html"
    )

# =========================
# HISTORY
# =========================

@app.route("/history")
def history():

    return render_template(
        "history.html"
    )

# =========================
# PREDICT
# =========================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # =========================
        # CHECK IMAGE
        # =========================

        if "image" not in request.files:

            return jsonify({
                "error":
                "No image uploaded."
            }), 400

        image = request.files["image"]

        if image.filename == "":

            return jsonify({
                "error":
                "No image selected."
            }), 400

        # =========================
        # SAFE FILENAME
        # =========================

        filename = secure_filename(
            image.filename
        )

        # UNIQUE NAME

        import uuid

        unique_name = (
            f"{uuid.uuid4().hex}_{filename}"
        )

        # =========================
        # SAVE IMAGE
        # =========================

        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            unique_name
        )

        image.save(image_path)

        # =========================
        # ROI VALUES
        # =========================

        x = int(
            request.form["x"]
        )

        y = int(
            request.form["y"]
        )

        w = int(
            request.form["w"]
        )

        h = int(
            request.form["h"]
        )

        # ROI VALIDATION

        if w <= 0 or h <= 0:

            return jsonify({
                "error":
                "Invalid ROI size."
            }), 400

        # =========================
        # RUN MODEL
        # =========================

        result = run_inference(
            image_path,
            x,
            y,
            w,
            h
        )

        # =========================
        # SUCCESS
        # =========================

        return jsonify({

            "label":
            result["label"],

            "confidence":
            result["confidence"],

            "gradcam":
            result["gradcam"]

        })

    except Exception as e:

        print("\n========== ERROR ==========")

        traceback.print_exc()

        print("===========================\n")

        return jsonify({

            "error": str(e)

        }), 500

# =========================
# START APP
# =========================

if __name__ == "__main__":

    app.run(
        debug=True
    )