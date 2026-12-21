
import os
import hashlib
import random
import shutil
from collections import defaultdict

SOURCE = r"data\Dog_Skin_Disease_Dataset"
DEST = r"data\Dog_Skin_Disease_6Class"

CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

OLD_SPLITS = ["train", "valid", "test"]
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

random.seed(42)

if os.path.exists(DEST):
    raise FileExistsError(
        f"{DEST} already exists. Rename or inspect it before running again."
    )

def get_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

# Hash images from the old dataset to prevent leakage
old_hashes = set()

for split in OLD_SPLITS:
    folder = os.path.join(SOURCE, split)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                old_hashes.add(get_hash(os.path.join(current, file)))

# Group new images by exact hash
groups = defaultdict(list)

for class_name in CLASSES:
    folder = os.path.join(SOURCE, class_name)

    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(current, file)
                groups[get_hash(path)].append((class_name, path))

# Keep only one image per hash, excluding old overlaps
# and images appearing under conflicting class labels
class_images = {name: [] for name in CLASSES}

excluded_old = 0
excluded_conflicts = 0
excluded_same_class = 0

for image_hash, items in groups.items():

    if image_hash in old_hashes:
        excluded_old += len(items)
        continue

    labels = set(item[0] for item in items)

    if len(labels) > 1:
        excluded_conflicts += len(items)
        continue

    class_name, path = items[0]
    class_images[class_name].append(path)

    excluded_same_class += len(items) - 1

# Create fresh train / valid / test splits
print("\n========== DATASET PREPARATION ==========")

for class_name in CLASSES:
    images = class_images[class_name]
    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    valid_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "valid": images[train_end:valid_end],
        "test": images[valid_end:]
    }

    for split, paths in splits.items():
        target = os.path.join(DEST, split, class_name)
        os.makedirs(target, exist_ok=True)

        for index, source_path in enumerate(paths):
            filename = f"{index:05d}_{os.path.basename(source_path)}"
            shutil.copy2(
                source_path,
                os.path.join(target, filename)
            )

    print(
        f"{class_name}: "
        f"Train={len(splits['train'])}, "
        f"Valid={len(splits['valid'])}, "
        f"Test={len(splits['test'])}"
    )

print("\n========== CLEANING SUMMARY ==========")
print("Old dataset overlaps excluded:", excluded_old)
print("Cross-class conflicts excluded:", excluded_conflicts)
print("Same-class duplicate copies excluded:", excluded_same_class)
print("Dataset created at:", DEST)
print("\nOriginal images were not modified.")
