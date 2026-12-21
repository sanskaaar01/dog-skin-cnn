
import os
import imagehash
from PIL import Image
from collections import defaultdict
from itertools import combinations

ROOT = r"data\Dog_Skin_Disease_Dataset"
OUTPUT = r"outputs\near_duplicate_report.txt"

CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

records = []

for class_name in CLASSES:
    folder = os.path.join(ROOT, class_name)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(current, file)

                try:
                    with Image.open(path) as img:
                        phash = imagehash.phash(img.convert("RGB"))

                    records.append((class_name, path, phash))

                except Exception as e:
                    print("Skipped:", path, e)

print("Images hashed:", len(records))

matches = []

for a, b in combinations(records, 2):
    distance = a[2] - b[2]

    # Similarity threshold; lower means more similar
    if distance <= 5:
        matches.append((distance, a, b))

matches.sort(key=lambda x: x[0])

os.makedirs("outputs", exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    f.write("NEAR DUPLICATE REPORT\n")
    f.write("=====================\n")
    f.write(f"Images checked: {len(records)}\n")
    f.write(f"Matches found: {len(matches)}\n\n")

    for distance, a, b in matches:
        f.write(f"Distance: {distance}\n")
        f.write(f"{a[0]}: {a[1]}\n")
        f.write(f"{b[0]}: {b[1]}\n")
        f.write("-" * 70 + "\n")

print("Near-duplicate matches:", len(matches))
print("Report saved:", OUTPUT)
