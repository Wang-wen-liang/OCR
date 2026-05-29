"""Convert ancient character XML annotations to YOLO format."""
import xml.etree.ElementTree as ET
import os, shutil, random, math
from pathlib import Path


DATA_DIR = Path("./data/train")
OUTPUT_DIR = Path("./processed_data")
CATEGORY = "character"
random.seed(42)


def parse_position(pos_str: str):
    """Parse position string to x1,y1,x2,y2 bounding box.
    Supports: 'x1,y1,x2,y2' and 'x1,y1;x2,y2;x3,y3;...' (polygon).
    """
    if not pos_str or pos_str == '-1':
        return None
    parts = pos_str.split(';')
    if len(parts) == 1:
        coords = [int(x) for x in pos_str.split(',')]
        if len(coords) == 4:
            return coords
        return None
    xs, ys = [], []
    for part in parts:
        xy = part.split(',')
        if len(xy) == 2:
            xs.append(int(xy[0]))
            ys.append(int(xy[1]))
    if xs and ys:
        return [min(xs), min(ys), max(xs), max(ys)]
    return None


def convert_xml(xml_path: str):
    """Convert single XML to YOLO label lines."""
    with open(xml_path, 'rb') as f:
        raw = f.read()
    try:
        root = ET.fromstring(raw.decode('utf-16'))
    except:
        root = ET.fromstring(raw.decode('utf-8'))
    page_w = int(root.attrib['width'])
    page_h = int(root.attrib['height'])
    chars = root.findall('.//char')
    boxes = []
    for ch in chars:
        pos_str = ch.attrib.get('position', '')
        bbox = parse_position(pos_str)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(x1, page_w - 1))
        y1 = max(0, min(y1, page_h - 1))
        x2 = max(0, min(x2, page_w - 1))
        y2 = max(0, min(y2, page_h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = ((x1 + x2) / 2) / page_w
        cy = ((y1 + y2) / 2) / page_h
        bw = (x2 - x1) / page_w
        bh = (y2 - y1) / page_h
        boxes.append((0, cx, cy, bw, bh))
    return page_w, page_h, boxes


def main():
    xml_files = sorted(DATA_DIR.glob("*.xml"))
    pairs = []
    for xml_path in xml_files:
        img_path = xml_path.with_suffix(".png")
        if not img_path.exists():
            img_path = xml_path.with_suffix(".jpg")
            if not img_path.exists():
                continue
        pairs.append((xml_path, img_path))
    print(f"Total valid pairs: {len(pairs)}")

    random.shuffle(pairs)
    split_idx = math.ceil(len(pairs) * 0.8)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    for split in ["train", "val"]:
        for sub in ["images", "labels"]:
            (OUTPUT_DIR / split / sub).mkdir(parents=True, exist_ok=True)

    yaml_path = OUTPUT_DIR / "data.yaml"
    yaml_content = (
        f"train: {(OUTPUT_DIR.resolve() / 'train' / 'images')}\n"
        f"val: {(OUTPUT_DIR.resolve() / 'val' / 'images')}\n"
        f"nc: 1\n"
        f"names: ['{CATEGORY}']\n"
    )
    yaml_path.write_text(yaml_content)
    print(f"Wrote {yaml_path}")

    stats = {"total_boxes": 0, "skipped_no_boxes": 0, "converted": 0}
    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_dir = OUTPUT_DIR / split_name / "images"
        lbl_dir = OUTPUT_DIR / split_name / "labels"
        for xml_path, img_path in split_pairs:
            result = convert_xml(str(xml_path))
            if result is None:
                continue
            page_w, page_h, boxes = result
            if not boxes:
                stats["skipped_no_boxes"] += 1
                continue
            dst_img = img_dir / img_path.name
            shutil.copy2(str(img_path), str(dst_img))
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            with open(lbl_path, 'w') as f:
                for cls_id, cx, cy, bw, bh in boxes:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            stats["converted"] += 1
            stats["total_boxes"] += len(boxes)

    print(f"Converted {stats['converted']} images with {stats['total_boxes']} boxes")
    print(f"Dataset at: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
