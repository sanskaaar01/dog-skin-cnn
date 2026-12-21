
import random
import shutil
from pathlib import Path

SOURCE = Path("../b/dataset")
DEST = Path("data/Dog_Skin_Disease_Dataset")

random.seed(42)

# Original folder name : Model class name
CLASS_MAPPING = {
    "Bacterial_dermatosis": "bacterial dermatosis",
    "Fungal_infections": "fungal infection",
    "healthy": "healthy",
    "Hypersensitivity_allergic_dermatosis": "hypersensitivity dermatitis",
}

for split in ["train", "valid", "test"]:
    for class_name in CLASS_MAPPING.values():
        (DEST / split / class_name).mkdir(parents=True, exist_ok=True)

for original_name, class_name in CLASS_MAPPING.items():
    source_folder = SOURCE / original_name

    images = [
        p for p in source_folder.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp"]
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.8)
    valid_end = train_end + int(total * 0.1)

    splits = {
        "train": images[:train_end],
        "valid": images[train_end:valid_end],
        "test": images[valid_end:]
    }

    for split, files in splits.items():
        for file in files:
            shutil.copy2(
                file,
                DEST / split / class_name / file.name
            )

    print(f"\n{class_name}")
    for split, files in splits.items():
        print(f"  {split}: {len(files)} images")

print("\nDataset preparation completed!")
print(f"Dataset location: {DEST.resolve()}")
