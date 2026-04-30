import os
import pandas as pd

base_path = r"C:\m1\NEW ONE.v1i.tensorflow"
splits = ["train", "valid", "test"]
all_classes = set()

for split in splits:
    csv_path = os.path.join(base_path, split, "_annotations.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        all_classes.update(df["class"].unique())

print("✅ Found classes:")
for i, name in enumerate(sorted(all_classes), 1):
    print(f"item {{\n  id: {i}\n  name: '{name}'\n}}")
