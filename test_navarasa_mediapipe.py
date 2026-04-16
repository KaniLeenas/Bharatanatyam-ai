import cv2
import tensorflow as tf
import numpy as np
import json
import os

model = tf.keras.models.load_model("models/navarasa_model.h5")

with open("models/navarasa_classes.json", "r") as f:
    class_names = json.load(f)

# auto image
folder = os.path.join("dataset/Navarasa", class_names[0])
img_file = os.listdir(folder)[0]
img_path = os.path.join(folder, img_file)

print("Using image:", img_path)

image = cv2.imread(img_path)

if image is None:
    print("❌ Image not found")
    exit()

# 🔥 SIMPLE FACE CROP (WORKING)
h, w, _ = image.shape
face_crop = image[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]

face_crop = cv2.resize(face_crop, (224, 224))
face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

img_array = np.expand_dims(face_crop, axis=0) / 255.0

prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]
confidence = float(np.max(prediction)) * 100

print("Predicted Navarasa:", predicted_class)
print(f"Confidence: {confidence:.2f}%")