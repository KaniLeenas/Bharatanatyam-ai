import pandas as pd
import os

folder = "dataset/mudra/bharatanatyam-mudra-dataset"

for file_name in os.listdir(folder):
    if file_name.endswith(".parquet"):
        file_path = os.path.join(folder, file_name)
        print(f"Testing: {file_path}")
        try:
            df = pd.read_parquet(file_path)
            print("Success")
            print(df.head())
            print("Columns:", df.columns)
        except Exception as e:
            print("Failed:", e)
        print("-" * 50)

df = pd.read_parquet("dataset/mudra/bharatanatyam-mudra-dataset/data/train-00000-of-00002.parquet")
print(df.head())
print(df.columns)
print("Total rows:", len(df))