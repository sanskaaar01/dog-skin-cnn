
from pathlib import Path
import shutil

SOURCE = Path("data/Dog_Skin_Disease_Dataset/train/bacterial dermatosis")
DEST = Path("outputs/quarantine")

suspicious_files = [
    "atopic_dermatitis_in_cats_causes_symptoms_and_treatment_4206.webp",
    "fungal_dermatitis_4935_11_600.webp",
    "seborrheic_dermatitis_4935_10_600.webp",
]

DEST.mkdir(parents=True, exist_ok=True)

for filename in suspicious_files:
    src = SOURCE / filename

    if src.exists():
        shutil.copy2(src, DEST / filename)
        print("Copied for review:", filename)
    else:
        print("Not found:", filename)

print("\nOriginal dataset preserved.")
