
from pathlib import Path
from collections import defaultdict
import hashlib

DATASET = Path("data/Dog_Skin_Disease_Dataset")

hash_map = defaultdict(list)

for split in ["train", "valid", "test"]:
    for image in (DATASET / split).rglob("*"):
        if image.is_file() and image.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            digest = hashlib.md5(image.read_bytes()).hexdigest()
            hash_map[digest].append((split, str(image)))

duplicates = {
    digest: files
    for digest, files in hash_map.items()
    if len(files) > 1
}

print("Total duplicate groups:", len(duplicates))

for files in duplicates.values():
    print("\nDuplicate image:")
    for split, path in files:
        print(f"  {split}: {path}")
