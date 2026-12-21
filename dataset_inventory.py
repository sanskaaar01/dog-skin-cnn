
from pathlib import Path
from PIL import Image
import csv

DATASET = Path("data/Dog_Skin_Disease_Dataset")

splits = ["train", "valid", "test"]

rows = []

for split in splits:
    split_dir = DATASET / split

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        for file in class_dir.iterdir():
            if not file.is_file():
                continue

            try:
                with Image.open(file) as img:
                    width, height = img.size
                    image_format = img.format

                rows.append({
                    "split": split,
                    "class": class_dir.name,
                    "filename": file.name,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "size_kb": round(file.stat().st_size / 1024, 2),
                    "status": "pending_review"
                })

            except Exception as error:
                rows.append({
                    "split": split,
                    "class": class_dir.name,
                    "filename": file.name,
                    "width": None,
                    "height": None,
                    "format": None,
                    "size_kb": round(file.stat().st_size / 1024, 2),
                    "status": f"unreadable: {error}"
                })

output = Path("outputs/dataset_inventory.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Inventory generated successfully!")
print("Total files:", len(rows))
print("Saved at:", output.resolve())
