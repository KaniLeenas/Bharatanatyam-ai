import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
import os

model = tf.keras.models.load_model("models/navarasa_model.h5")

class_names = sorted([
    d for d in os.listdir("dataset/Navarasa")
    if os.path.isdir(os.path.join("dataset/Navarasa", d))
])

folder = os.path.join("dataset/Navarasa", class_names[0])
img_file = os.listdir(folder)[0]
img_path = os.path.join(folder, img_file)

print("Testing image:", img_path)

img = load_img(img_path, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]
confidence = float(np.max(prediction)) * 100

print("Predicted Navarasa:", predicted_class)
print(f"Confidence: {confidence:.2f}%")