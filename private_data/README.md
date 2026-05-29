# Private Data — Supplementary Oracle Bone Script Data

## Data Sources

### 1. HUST-OBC Dataset (Primary)

The primary training dataset is the **HUST-OBC** (Huazhong University of Science and Technology Oracle Bone Corpus).

**Source**: Publicly available oracle bone script dataset from HUST.

**Data composition**:

| Subset | Description | Size |
|--------|-------------|------|
| `deciphered/` | Labeled character images, organized by class ID | ~1590 character classes |
| `GuoXueDaShi_1390/` | Additional labeled characters from Guoxue Dashi website | 1392 classes |
| `undeciphered/` | Undeciphered character images | ~9410 images (3 splits) |

**Source codes** (from filename prefixes):
- `G_` — GuoXueDaShi (国学大师网站)
- `X_` — New Compilation of Oracle Bone Scripts (新编甲骨文形态表)
- `L_` — Oracle Bone Script: Six Digit Numerical Code (甲骨文六位数字码)
- `Y_` — YinQiWenYuan website (殷契文渊网站)
- `H_` — HWOBC dataset

### 2. Augmented Data

During training, the following data augmentation techniques are applied:
- Random affine transformations (±10° rotation, ±5% translation, 0.9–1.1x scale)
- Color jittering (brightness ±0.2, contrast ±0.2)
- Mosaic augmentation (for YOLO detection training)

### 3. Pre-trained Models

- **YOLOv8m** (from Ultralytics) — used as initial checkpoint for detection training
- **EfficientNet-B0** (ImageNet pretrained from torchvision) — used as backbone for classifier

Both are loaded via standard deep learning frameworks and do not constitute external private data.

## Notes

These supplementary data sources are used to improve model robustness and accuracy,
particularly for rare character variants and challenging calligraphic styles.
