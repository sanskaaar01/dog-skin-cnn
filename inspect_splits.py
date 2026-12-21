
import os

ROOT = r"data\Dog_Skin_Disease_Dataset"

classes = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

for class_name in classes:
    path = os.path.join(ROOT, class_name)

    print(f"\n========== {class_name} ==========")

    if not os.path.isdir(path):
        print("Folder not found")
        continue

    for item in sorted(os.listdir(path)):
        item_path = os.path.join(path, item)

        if os.path.isdir(item_path):
            count = sum(
                1 for f in os.listdir(item_path)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".webp", ".bmp")
                )
            )
            print(f"{item}/ : {count} images")
