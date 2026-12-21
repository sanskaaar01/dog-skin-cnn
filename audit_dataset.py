
from pathlib import Path
from PIL import Image, ImageDraw
import math

DATA = Path("data/Dog_Skin_Disease_Dataset/train")
OUTPUT = Path("outputs/dataset_audit")

CLASSES = [
    "bacterial dermatosis",
    "fungal infection",
    "healthy",
    "hypersensitivity dermatitis"
]

THUMB_W, THUMB_H = 170, 135
COLS, ROWS = 5, 10
PER_PAGE = COLS * ROWS

for class_name in CLASSES:
    files = sorted([
        f for f in (DATA / class_name).iterdir()
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ])

    class_output = OUTPUT / class_name
    class_output.mkdir(parents=True, exist_ok=True)

    for page_num in range(math.ceil(len(files) / PER_PAGE)):
        page_files = files[
            page_num * PER_PAGE:(page_num + 1) * PER_PAGE
        ]

        sheet = Image.new(
            "RGB",
            (COLS * THUMB_W, ROWS * (THUMB_H + 35)),
            "white"
        )
        draw = ImageDraw.Draw(sheet)

        for i, file in enumerate(page_files):
            try:
                img = Image.open(file).convert("RGB")
                img.thumbnail((THUMB_W - 10, THUMB_H - 10))

                x = (i % COLS) * THUMB_W
                y = (i // COLS) * (THUMB_H + 35)

                px = x + (THUMB_W - img.width) // 2
                py = y + (THUMB_H - img.height) // 2

                sheet.paste(img, (px, py))
                draw.text(
                    (x + 4, y + THUMB_H),
                    file.name[:25],
                    fill="black"
                )

            except Exception as e:
                print("Could not read:", file, e)

        output_file = class_output / f"page_{page_num + 1:02d}.jpg"
        sheet.save(output_file, quality=90)
        print("Created:", output_file)

print("\nDataset audit sheets generated!")
