
import os

ROOT = "data"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

print("\n========== DATASET STRUCTURE ==========\n")

for current_root, dirs, files in os.walk(ROOT):
    dirs.sort()
    files.sort()

    level = current_root.replace(ROOT, "").count(os.sep)
    indent = "    " * level

    folder_name = os.path.basename(current_root) or ROOT
    image_count = sum(
        file.lower().endswith(IMAGE_EXTENSIONS)
        for file in files
    )

    print(f"{indent}{folder_name}/  [{image_count} images]")

    for file in files:
        if file.lower().endswith(IMAGE_EXTENSIONS):
            print(f"{indent}    {file}")

print("\n========== SCAN COMPLETE ==========")
