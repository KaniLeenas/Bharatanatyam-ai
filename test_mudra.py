import cv2
import tensorflow as tf
import numpy as np
import json
import os

# Load model
model = tf.keras.models.load_model("models/mudra_model.h5")

# 🔥 Use correct class order
with open("models/mudra_classes.json", "r") as f:
    class_names = json.load(f)

# Select test image
folder = "dataset/mudra/tripathaka"
img_file = os.listdir(folder)[0]
img_path = os.path.join(folder, img_file)

print("Testing image:", img_path)

# Read image
image = cv2.imread(img_path)

if image is None:
    print("❌ Image not found")
    exit()

# 🔥 HAND CROP (IMPORTANT)
h, w, _ = image.shape

hand_crop = image[
    int(h * 0.3):int(h * 0.9),
    int(w * 0.2):int(w * 0.8)
]

# Resize + normalize
hand_crop = cv2.resize(hand_crop, (224, 224))
hand_crop = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB)

img_array = np.expand_dims(hand_crop, axis=0) / 255.0

# Prediction
prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]
confidence = float(np.max(prediction)) * 100

# 🔥 Top 3 predictions
top3 = np.argsort(prediction[0])[-3:][::-1]

print("\n✅ Predicted Mudra:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

print("\n🔹 Top 3 Predictions:")
for i in top3:
    print(f"{class_names[i]} → {prediction[0][i]*100:.2f}%")