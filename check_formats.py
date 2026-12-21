
from pathlib import Path
from collections import Counter, defaultdict

DATA = Path("data/Dog_Skin_Disease_Dataset")

formats = Counter()
files_by_extension = defaultdict(list)

for image in DATA.rglob("*"):
    if image.is_file():
        ext = image.suffix.lower()
        formats[ext] += 1
        files_by_extension[ext].append(str(image))

print("IMAGE FORMAT COUNTS:")
for ext, count in formats.items():
    print(f"{ext}: {count}")

print("\nFORMATS THAT TENSORFLOW MAY NOT LOAD:")
supported = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

for ext, files in files_by_extension.items():
    if ext not in supported:
        print(f"\n{ext}: {len(files)} files")
        for file in files:
            print(file)
