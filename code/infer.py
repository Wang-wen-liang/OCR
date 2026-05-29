"""
OBC OCR Inference: YOLOv8 (detection) -> EfficientNet-B0 + ArcFace (classification).
Reads images from ./data/eval/, outputs predictions to ./result/prediction.json.
"""
import json, os, sys, argparse, traceback
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from ultralytics import YOLO


# --- Model architectures (must match training) ---

class ArcFace(nn.Module):
    def __init__(self, embedding_dim, num_classes, s=30.0, m=0.50):
        super().__init__()
        self.s = s
        self.m = m
        self.W = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))

    def forward(self, x, labels=None):
        x = F.normalize(x, dim=1)
        W = F.normalize(self.W, dim=1)
        cosine = F.linear(x, W)
        return cosine * self.s


class OBCModel(nn.Module):
    def __init__(self, num_classes, embedding_dim=512):
        super().__init__()
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.arcface = ArcFace(embedding_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.embedding(x)
        return self.arcface(x)


# --- Inference pipeline ---

CLS_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@torch.no_grad()
def classify_crops(model, char_map, crops, device):
    if not crops:
        return []
    tensors = torch.stack([CLS_TRANSFORM(c) for c in crops]).to(device)
    logits = model(tensors)
    probs = F.softmax(logits, dim=1)
    scores, indices = probs.max(dim=1)
    return [(char_map.get(i.item(), f"ID_{i.item()}"), s.item()) for i, s in zip(indices, scores)]


def process_image(image_path, detector, classifier, char_map, device, yolo_conf=0.25, yolo_iou=0.45):
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return []
    img_h, img_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    results = detector(img_rgb, conf=yolo_conf, iou=yolo_iou, verbose=False)
    if not results or results[0].boxes is None:
        return []
    boxes = results[0].boxes

    dets, crops = [], []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        px, py = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(img_w, x2 + px), min(img_h, y2 + py)
        crops.append(pil_img.crop((cx1, cy1, cx2, cy2)))
        dets.append((x1, y1, x2, y2))

    cls_results = classify_crops(classifier, char_map, crops, device)

    output = []
    for (x1, y1, x2, y2), (char, _) in sorted(zip(dets, cls_results), key=lambda e: (e[0][1], e[0][0])):
        output.append({"bbox": [x1, y1, x2 - x1, y2 - y1], "text": char})
    return output


def find_images(input_dir):
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    input_path = Path(input_dir)
    if input_path.exists():
        return sorted(p for p in input_path.iterdir() if p.suffix.lower() in suffixes)
    return []


def load_models(yolo_path, cls_path, device):
    print(f"Loading YOLO from {yolo_path}")
    detector = YOLO(yolo_path)

    print(f"Loading classifier from {cls_path}")
    ckpt = torch.load(cls_path, map_location="cpu", weights_only=False)
    num_classes = ckpt["num_classes"]
    char_map = ckpt["char_map"]
    model = OBCModel(num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"  {num_classes} classes, device={device}")
    return detector, model, char_map


def main():
    parser = argparse.ArgumentParser(description="OBC OCR Inference")
    parser.add_argument("--input", default="./data/eval", help="Input image directory")
    parser.add_argument("--output", default="./result/prediction.json", help="Output prediction file")
    parser.add_argument("--yolo-model", default="./checkpoint/detection/best_yolo.pt")
    parser.add_argument("--cls-model", default="./checkpoint/classification/best_cls.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-iou", type=float, default=0.45)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(Path(args.output).parent, exist_ok=True)
    print(f"Device: {args.device}")

    image_paths = find_images(args.input)
    print(f"Images found: {len(image_paths)} in {args.input}")

    results = {}
    if not image_paths:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("No images found; empty result written.")
        return

    detector, classifier, char_map = load_models(args.yolo_model, args.cls_model, args.device)

    for idx, img_path in enumerate(image_paths, start=1):
        if idx == 1 or idx % 20 == 0:
            print(f"[{idx}/{len(image_paths)}] {img_path.name}")
        try:
            results[img_path.stem] = process_image(
                img_path, detector, classifier, char_map, args.device,
                args.yolo_conf, args.yolo_iou
            )
        except Exception:
            traceback.print_exc()
            results[img_path.stem] = []

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in results.values())
    print(f"Done. {len(results)} images, {total} characters. Saved: {args.output}")


if __name__ == "__main__":
    main()
