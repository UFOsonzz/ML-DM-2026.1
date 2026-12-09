import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "hello-og-helmet-safety"
OUTPUT_DIR = ROOT / "data" / "processed"

SPLITS = {"train": "train", "val": "valid", "test": "test"}
CLASS_NAMES = ["helmet", "no-helmet"]
# Collapse helmet-condition variants to the helmet-present class, while keeping
# no-helmet separate. Drop unrelated objects such as bikes and number plates.
CLASS_MAP = {
    "helmet": 0,
    "helmetbike": 0,
    "helmet bike": 0,
    "full faced": 0,
    "half faced": 0,
    "invalid": 0,
    "no helmet": 1,
    "nohelmet": 1,
}

with open(RAW_DIR / "data.yaml", encoding="utf-8") as f:
    old_names = yaml.safe_load(f)["names"]

id_map = {}
for old_id, name in enumerate(old_names):
    name = name.lower().replace("-", " ")
    if name in CLASS_MAP:
        id_map[old_id] = CLASS_MAP[name]

assert set(id_map.values()) == {0, 1}, f"Unexpected class names: {old_names}"

shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
objects = [0, 0]

for split, folder in SPLITS.items():
    (OUTPUT_DIR / "images" / split).mkdir(parents=True)
    (OUTPUT_DIR / "labels" / split).mkdir(parents=True)
    count = 0

    for image in (RAW_DIR / folder / "images").glob("*.jpg"):
        label = RAW_DIR / folder / "labels" / (image.stem + ".txt")
        if not label.exists():
            continue

        lines = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) in id_map:
                new_id = id_map[int(parts[0])]
                lines.append(f"{new_id} {' '.join(parts[1:])}")
                objects[new_id] += 1

        # Retain images with no helmet labels as useful negative examples. This
        # includes images whose original annotations only describe bikes/plates.
        shutil.copy(image, OUTPUT_DIR / "images" / split / image.name)
        (OUTPUT_DIR / "labels" / split / label.name).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        count += 1

    print(f"{split}: {count} images")

print(f"helmet: {objects[0]} objects, no-helmet: {objects[1]} objects")

config = {
    "path": str(OUTPUT_DIR),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": CLASS_NAMES,
}
with open(OUTPUT_DIR / "data.yaml", "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)
