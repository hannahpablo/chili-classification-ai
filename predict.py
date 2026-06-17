import os
import uuid

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import numpy as np
import cv2

# =========================
# BASE DIR
# =========================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# =========================
# MODEL
# =========================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "resnet50_chili_finetuned.keras"
)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# =========================
# RESULTS
# =========================

RESULTS_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "results"
)

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)

# =========================
# RESIZE
# =========================

def resize_with_padding(
    image,
    target_size=(224, 224)
):

    h, w = image.shape[:2]

    scale = min(
        target_size[0] / w,
        target_size[1] / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w, new_h)
    )

    canvas = np.zeros(
        (target_size[1], target_size[0], 3),
        dtype=np.uint8
    )

    x_offset = (
        target_size[0] - new_w
    ) // 2

    y_offset = (
        target_size[1] - new_h
    ) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    return canvas

# =========================
# GRADCAM
# =========================

def generate_gradcam(
    model,
    image_tensor
):

    base_model = model.layers[0]

    last_conv_layer = base_model.get_layer(
        "conv5_block3_out"
    )

    grad_model = tf.keras.models.Model(

        inputs=base_model.input,

        outputs=[
            last_conv_layer.output,
            base_model.output
        ]

    )

    with tf.GradientTape() as tape:

        conv_outputs, preds = grad_model(
            image_tensor
        )

        x = preds

        for layer in model.layers[1:]:

            x = layer(x)

        pred_index = tf.argmax(
            x[0]
        )

        loss = x[:, pred_index]

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(
        heatmap
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap /= (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()

# =========================
# MAIN INFERENCE
# =========================

def run_inference(
    image_path,
    x,
    y,
    w,
    h
):

    img_bgr = cv2.imread(
        image_path
    )

    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    roi = img_rgb[
        y:y+h,
        x:x+w
    ]

    roi_resized = resize_with_padding(
        roi
    )

    input_tensor = roi_resized.astype(
        np.float32
    )

    input_tensor = np.expand_dims(
        input_tensor,
        axis=0
    )

    input_tensor = tf.keras.applications.resnet50.preprocess_input(
        input_tensor
    )

    prediction = model.predict(
        input_tensor,
        verbose=0
    )[0][0]

    if prediction > 0.5:

        label = "not_chili"

        confidence = prediction * 100

    else:

        label = "chili"

        confidence = (
            1 - prediction
        ) * 100

    # =========================
    # GRADCAM
    # =========================

    heatmap = generate_gradcam(
        model,
        input_tensor
    )

    heatmap = cv2.resize(
        heatmap,
        (224, 224)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        roi_resized.astype("uint8"),
        0.6,
        heatmap,
        0.4,
        0
    )

    # =========================
    # UNIQUE FILE
    # =========================

    filename = (
        f"{uuid.uuid4().hex}.jpg"
    )

    result_path = os.path.join(
        RESULTS_FOLDER,
        filename
    )

    cv2.imwrite(

        result_path,

        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR
        )

    )

    return {

        "label": label,

        "confidence": round(
            confidence,
            2
        ),

        "gradcam":
        f"static/results/{filename}"

    }