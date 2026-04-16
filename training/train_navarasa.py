import tensorflow as tf
import json
from pathlib import Path

# Paths
dataset_path = "dataset/Navarasa"
img_size = (224, 224)
batch_size = 32
seed = 123
epochs = 12   # 🔥 increase training

if not Path(dataset_path).exists():
    raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

# Load dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=seed,
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=seed,
    image_size=img_size,
    batch_size=batch_size
)

class_names = train_ds.class_names
print("Navarasa classes:", class_names)

# 🔥 SAVE CLASS ORDER (VERY IMPORTANT)
Path("models").mkdir(exist_ok=True)

with open("models/navarasa_classes.json", "w") as f:
    json.dump(class_names, f)

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 🔥 DATA AUGMENTATION
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.2),
])

# 🔥 TRANSFER LEARNING MODEL (VERY POWERFUL)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Rescaling(1./255),
    data_augmentation,
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# Compile
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# Save model
model.save("models/navarasa_model.h5")

print("Navarasa model saved: models/navarasa_model.h5")
print("Navarasa classes saved: models/navarasa_classes.json")