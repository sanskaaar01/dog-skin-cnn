
import os
import hashlib
from collections import defaultdict

ROOT = r"data\Dog_Skin_Disease_Dataset"

CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

hash_groups = defaultdict(list)
total_images = 0

def get_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)

    return h.hexdigest()


for class_name in CLASSES:
    folder = os.path.join(ROOT, class_name)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(current, file)
                total_images += 1
                image_hash = get_hash(path)

                hash_groups[image_hash].append(
                    (class_name, path)
                )


duplicate_groups = [
    items for items in hash_groups.values()
    if len(items) > 1
]

cross_class_groups = [
    items for items in duplicate_groups
    if len(set(item[0] for item in items)) > 1
]

print("\n========== DUPLICATE REPORT ==========")
print("Total images:", total_images)
print("Unique images:", len(hash_groups))
print("Duplicate groups:", len(duplicate_groups))
print("Cross-class duplicate groups:", len(cross_class_groups))
print(
    "Extra duplicate copies:",
    total_images - len(hash_groups)
)

print("\n========== CROSS-CLASS EXAMPLES ==========")

for group in cross_class_groups[:20]:
    print("\nDuplicate group:")

    for class_name, path in group:
        print(f"  {class_name}: {path}")

print("\nAudit complete. No files were changed.")
