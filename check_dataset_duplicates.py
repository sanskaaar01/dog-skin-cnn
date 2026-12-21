
import os
import hashlib
from collections import defaultdict

ROOT = r"data\Dog_Skin_Disease_Dataset"

OLD_SPLITS = ["train", "valid", "test"]

NEW_CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

def get_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

old_hashes = defaultdict(list)

for split in OLD_SPLITS:
    split_path = os.path.join(ROOT, split)

    for folder, _, files in os.walk(split_path):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(folder, file)
                old_hashes[get_hash(path)].append(path)

matches = 0
new_total = 0

for class_name in NEW_CLASSES:
    folder = os.path.join(ROOT, class_name)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(current, file)
                new_total += 1

                if get_hash(path) in old_hashes:
                    matches += 1

print("New dataset images:", new_total)
print("Exact duplicates across all old splits:", matches)
print("Unique new images by exact hash:", new_total - matches)
