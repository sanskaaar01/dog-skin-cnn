
import os
import random
from PIL import Image, ImageDraw

ROOT = r"data\Dog_Skin_Disease_Dataset"
OUTPUT = r"outputs\new_dataset_preview"

CLASSES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm"
]

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

os.makedirs(OUTPUT, exist_ok=True)

for class_name in CLASSES:
    folder = os.path.join(ROOT, class_name)

    images = []
    for current, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                images.append(os.path.join(current, file))

    selected = random.sample(images, min(20, len(images)))

    cell_w, cell_h = 180, 160
    cols = 4
    rows = (len(selected) + cols - 1) // cols

    sheet = Image.new(
        "RGB",
        (cols * cell_w, rows * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(selected):
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((cell_w - 10, cell_h - 35))

            x = (i % cols) * cell_w
            y = (i // cols) * cell_h

            sheet.paste(img, (x + 5, y + 5))
            draw.text(
                (x + 5, y + cell_h - 25),
                os.path.basename(path)[:24],
                fill="black"
            )
        except Exception as e:
            print("Skipped:", path, e)

    output_path = os.path.join(
        OUTPUT,
        class_name.replace(" ", "_") + ".jpg"
    )

    sheet.save(output_path)
    print("Saved:", output_path)

print("\nAll previews generated.")
