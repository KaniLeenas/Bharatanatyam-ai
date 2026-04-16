import os
import io
import pandas as pd
from PIL import Image

parquet_files = [
    "dataset/mudra/bharatanatyam-mudra-dataset/data/train-00000-of-00002.parquet",
    "dataset/mudra/bharatanatyam-mudra-dataset/data/train-00001-of-00002.parquet"
]

output_dir = "dataset/mudra"
os.makedirs(output_dir, exist_ok=True)

total_saved = 0

for parquet_file in parquet_files:
    print(f"Reading: {parquet_file}")
    df = pd.read_parquet(parquet_file)

    for i, row in df.iterrows():
        try:
            label = str(row["label"]).strip().lower()
            image_data = row["image"]

            label_dir = os.path.join(output_dir, label)
            os.makedirs(label_dir, exist_ok=True)

            img = Image.open(io.BytesIO(image_data["bytes"])).convert("RGB")

            img_path = os.path.join(label_dir, f"{total_saved}.jpg")
            img.save(img_path)

            total_saved += 1

            if total_saved % 500 == 0:
                print(f"Saved {total_saved} images...")

        except Exception as e:
            print(f"Skipping row {i}: {e}")

print(f"Done. Total images saved: {total_saved}")