import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# =====================================================
# LOAD MODEL
# =====================================================

MODEL_PATH = r"C:\Users\Hannah Shane Pablo\Desktop\VSCode\chili-ai\model\resnet50_chili_finetuned.keras"

model = load_model(MODEL_PATH)

# =====================================================
# LOAD IMAGE
# =====================================================

IMAGE_PATH = r"C:\Users\Hannah Shane Pablo\Downloads\madamidami.jpg"

img_bgr = cv2.imread(IMAGE_PATH)

if img_bgr is None:
    raise ValueError("Image not found.")

img_rgb = cv2.cvtColor(
    img_bgr,
    cv2.COLOR_BGR2RGB
)

# =====================================================
# RESIZE WITH PADDING
# =====================================================

def resize_with_padding(image, target_size=(224, 224)):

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

    x_offset = (target_size[0] - new_w) // 2
    y_offset = (target_size[1] - new_h) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    return canvas

# =====================================================
# STEP 1 — DRAW ROI
# =====================================================

print("\n================================")
print("DRAW ROI AROUND THE CHILI")
print("Press ENTER or SPACE to confirm")
print("================================\n")

x, y, w, h = cv2.selectROI(
    "Select Chili ROI",
    img_bgr,
    showCrosshair=False,
    fromCenter=False
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    raise ValueError("ROI selection cancelled.")

# =====================================================
# STEP 2 — CROP ROI
# =====================================================

roi = img_rgb[y:y+h, x:x+w]

# =====================================================
# STEP 3 — RESIZE ROI
# =====================================================

roi_resized = resize_with_padding(roi)

# =====================================================
# STEP 4 — PREPROCESS
# =====================================================

input_tensor = roi_resized.astype(np.float32)

input_tensor = np.expand_dims(
    input_tensor,
    axis=0
)

input_tensor = tf.keras.applications.resnet50.preprocess_input(
    input_tensor
)

# =====================================================
# STEP 5 — PREDICT
# =====================================================

prediction = model.predict(
    input_tensor,
    verbose=0
)[0][0]

if prediction > 0.5:

    label = "not_chili"
    confidence = prediction * 100

else:

    label = "chili"
    confidence = (1 - prediction) * 100

print("\n========== RESULT ==========")
print(f"Prediction : {label}")
print(f"Confidence : {confidence:.2f}%")
print("============================")

# =====================================================
# STEP 6 — GRADCAM
# =====================================================

def generate_gradcam(model, image_tensor):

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

        pred_index = tf.argmax(x[0])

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

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap /= (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()

heatmap = generate_gradcam(
    model,
    input_tensor
)

# =====================================================
# STEP 7 — CREATE HEATMAP
# =====================================================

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

# =====================================================
# STEP 8 — OVERLAY
# =====================================================

overlay = cv2.addWeighted(
    roi_resized.astype("uint8"),
    0.6,
    heatmap,
    0.4,
    0
)

# =====================================================
# STEP 9 — DRAW ROI BOX
# =====================================================

boxed = img_rgb.copy()

# Create overlay copy
overlay_box = boxed.copy()

# Draw filled translucent rectangle
cv2.rectangle(
    overlay_box,
    (x, y),
    (x + w, y + h),
    (255, 0, 0),   # red
    -1             # filled
)

# Blend transparency
alpha = 0.18

boxed = cv2.addWeighted(
    overlay_box,
    alpha,
    boxed,
    1 - alpha,
    0
)

# Thin border
cv2.rectangle(
    boxed,
    (x, y),
    (x + w, y + h),
    (255, 0, 0),
    2
)

# =====================================================
# STEP 10 — DISPLAY RESULTS
# =====================================================

plt.figure(figsize=(15, 5))

# ORIGINAL IMAGE
plt.subplot(1, 3, 1)
plt.imshow(boxed)
plt.title("Selected ROI")
plt.axis("off")

# ROI PREVIEW
plt.subplot(1, 3, 2)
plt.imshow(roi_resized)
plt.title("ROI Preview")
plt.axis("off")

# HEATMAP RESULT
plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(
    f"{label}\nConfidence: {confidence:.2f}%"
)
plt.axis("off")

plt.tight_layout()
plt.show()