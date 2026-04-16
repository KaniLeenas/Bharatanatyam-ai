import cv2
import mediapipe as mp
import tensorflow as tf
import numpy as np
import os

model = tf.keras.models.load_model("models/navarasa_model.h5")

# fallback class names
class_names = sorted([
    d for d in os.listdir("dataset/Navarasa")
    if os.path.isdir(os.path.join("dataset/Navarasa", d))
])

img_path = os.path.join("dataset/Navarasa", class_names[0], os.listdir(os.path.join("dataset/Navarasa", class_names[0]))[0])

image = cv2.imread(img_path)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection()

results = face_detection.process(rgb)

if results.detections:
    bbox = results.detections[0].location_data.relative_bounding_box
    x, y, w_box, h_box = bbox.xmin, bbox.ymin, bbox.width, bbox.height

    h_img, w_img, _ = image.shape
    x1 = int(x * w_img)
    y1 = int(y * h_img)
    x2 = int((x + w_box) * w_img)
    y2 = int((y + h_box) * h_img)

    face_crop = image[y1:y2, x1:x2]

    face_crop = cv2.resize(face_crop, (224, 224))
    face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

    img_array = np.expand_dims(face_crop, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction)) * 100

    print("Predicted Navarasa:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

else:
    print("❌ No face detected")