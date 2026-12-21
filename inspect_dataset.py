
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

random.seed(42)

DATA = Path("data/Dog_Skin_Disease_Dataset")

classes = [
    "bacterial dermatosis",
    "fungal infection",
    "healthy",
    "hypersensitivity dermatitis"
]

fig, axes = plt.subplots(4, 5, figsize=(16, 12))

for row, class_name in enumerate(classes):
    files = [
        f for f in (DATA / "train" / class_name).iterdir()
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    samples = random.sample(files, min(5, len(files)))

    for col, file in enumerate(samples):
        img = Image.open(file).convert("RGB")
        axes[row, col].imshow(img)
        axes[row, col].set_title(file.name[:20], fontsize=8)
        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(class_name, fontsize=10)

plt.tight_layout()
plt.savefig("outputs/plots/dataset_preview.png", dpi=150)
plt.show()
