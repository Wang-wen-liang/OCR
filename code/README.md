# OBC OCR — Oracle Bone Script Character Recognition

## Overview

A two-stage OCR pipeline for recognizing oracle bone script (甲骨文) characters from ancient Chinese inscription images:

1. **Detection** — YOLOv8 detects individual character bounding boxes
2. **Classification** — EfficientNet-B0 backbone + ArcFace margin loss classifies each cropped character

## Pipeline

```
Input Image → YOLOv8 Detection → Crop with 10% padding → EfficientNet-B0 → ArcFace → Character Prediction
```

Characters are sorted top-to-bottom, left-to-right in the output.

## Directory Structure

```
project/
  ├── data/train/          ← Competition training data (provided at runtime)
  ├── data/eval/           ← Competition evaluation images (provided at runtime)
  ├── processed_data/      ← Data processing output examples
  ├── private_data/        ← Supplementary data documentation
  ├── checkpoint/
  │   ├── detection/       ← YOLO model weights
  │   └── classification/  ← Classification model weights
  ├── code/
  │   ├── prepare_data.py  ← XML annotations → YOLO format
  │   ├── train_yolo.py    ← YOLOv8 detection training
  │   ├── train_cls.py     ← EfficientNet-B0 + ArcFace training
  │   ├── infer.py         ← Inference pipeline
  │   ├── eval_ocr.py      ← Evaluation against XML ground truth
  │   ├── run.sh           ← Entry point script
  │   ├── requirements.txt
  │   └── README.md
  └── result/
      └── prediction.json  ← Output predictions
```

## Usage

### Inference (Evaluation)
```bash
cd /path/to/project
bash code/run.sh infer
```
Reads images from `./data/eval/`, outputs to `./result/prediction.json`.

### Training
```bash
bash code/run.sh train
```
- Step 1: `prepare_data.py` — convert XML annotations to YOLO format
- Step 2: `train_yolo.py` — train YOLOv8 detector
- Step 3: `train_cls.py` — train EfficientNet-B0 + ArcFace classifier

### Full Pipeline
```bash
bash code/run.sh all
```

### Custom Inference Options
```bash
python3 code/infer.py \
    --input ./data/eval \
    --output ./result/prediction.json \
    --yolo-model ./checkpoint/detection/best_yolo.pt \
    --cls-model ./checkpoint/classification/best_cls.pt \
    --yolo-conf 0.25 \
    --yolo-iou 0.45
```

### Evaluation
```bash
python3 code/eval_ocr.py \
    --pred ./result/prediction.json \
    --gt ./data/ground_truth \
    --iou 0.5 \
    --per-char
```

## Model Architecture

### Detection: YOLOv8
- **Backbone**: CSPDarknet with SPPF
- **Input**: 1280×1280
- **Output**: Bounding boxes with confidence scores
- Trained with cosine LR schedule, AdamW optimizer, early stopping at P@0.5 ≥ 0.85

### Classification: EfficientNet-B0 + ArcFace
- **Backbone**: EfficientNet-B0 (ImageNet pretrained)
- **Embedding**: 512-dim with BatchNorm and Dropout(0.2)
- **Head**: ArcFace (Additive Angular Margin Loss, s=30.0, m=0.50)
- **Input**: 128×128 RGB crops
- **Augmentation**: RandomAffine(±10°, ±5% translate, 0.9–1.1 scale), ColorJitter

## Data Processing

The `prepare_data.py` script converts XML annotations (UTF-16 encoded, with `<page>/<text>/<text_row>/<chunk>/<char>` hierarchy) into YOLO-format label files. Each character's bounding box is extracted from the `position` attribute and normalized to [0,1]. Supports both simple (x1,y1,x2,y2) and polygon-format positions. The data is split 80/20 for training/validation.

## Dependencies

- **OS**: Linux (Ubuntu 20.04+ recommended)
- **Python**: 3.9+
- **PyTorch**: 2.0+ (with CUDA 11.8+)
- **CUDA**: 11.8 or 12.1
- **Key packages**: ultralytics, torch, torchvision, opencv-python-headless, Pillow, numpy, scikit-learn, tqdm

See `requirements.txt` for full package list.

## Checkpoints

- `checkpoint/detection/best_yolo.pt` — Trained YOLOv8 detection model
- `checkpoint/classification/best_cls.pt` — Trained EfficientNet-B0 + ArcFace classifier (includes `char_map`, `num_classes`, `embedding_dim`)

## Notes

- All paths use relative paths (starting with `./`)
- No external network downloads are required at inference time
- The inference script supports GPU (CUDA) and CPU fallback
- Inference is stateless — each image is processed independently
