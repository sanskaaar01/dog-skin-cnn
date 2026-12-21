
import os
import csv
import hashlib
from collections import defaultdict

ROOT = r"data\Dog_Skin_Disease_Dataset"
OUTPUT = r"outputs\cross_class_duplicates.csv"

CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

groups = defaultdict(list)

for class_name in CLASSES:
    folder = os.path.join(ROOT, class_name)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(current, file)

                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(8192), b""):
                        h.update(chunk)

                groups[h.hexdigest()].append((class_name, path))

os.makedirs("outputs", exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Hash", "Class", "Image_Path"])

    for image_hash, items in groups.items():
        if len(set(item[0] for item in items)) > 1:
            for class_name, path in items:
                writer.writerow([image_hash, class_name, path])

print("Conflict report saved:", OUTPUT)
