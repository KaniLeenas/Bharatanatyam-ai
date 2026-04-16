with open("dataset/mudra/train-00000-of-00002.parquet", "rb") as f:
    first_bytes = f.read(200)

print(first_bytes)