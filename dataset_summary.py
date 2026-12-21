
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

extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

for class_name in classes:
    folder = os.path.join(ROOT, class_name)

    count = 0
    for current, _, files in os.walk(folder):
        count += sum(
            f.lower().endswith(extensions) for f in files
        )

    print(f"{class_name}: {count}")
