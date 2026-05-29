#!/bin/bash
set -euo pipefail

# OBC OCR Competition Entry Point
# Usage:
#   bash run.sh train    — run full training pipeline
#   bash run.sh infer    — run inference (default)
#   bash run.sh all      — train then infer

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "===== OBC OCR Pipeline ====="
echo "Working dir: $(pwd)"

# Check CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'unknown')"
fi
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null || true

MODE="${1:-infer}"

if [ "$MODE" = "train" ] || [ "$MODE" = "all" ]; then
    echo ""
    echo "========== Step 1: Data Preparation =========="
    python3 "$SCRIPT_DIR/prepare_data.py"

    echo ""
    echo "========== Step 2: Train YOLO Detector =========="
    python3 "$SCRIPT_DIR/train_yolo.py"

    echo ""
    echo "========== Step 3: Train Character Classifier =========="
    python3 "$SCRIPT_DIR/train_cls.py"
fi

if [ "$MODE" = "infer" ] || [ "$MODE" = "all" ]; then
    echo ""
    echo "========== Step 4: Run Inference =========="
    python3 "$SCRIPT_DIR/infer.py" \
        --input "./data/eval" \
        --output "./result/prediction.json" \
        --yolo-model "./checkpoint/detection/best_yolo.pt" \
        --cls-model "./checkpoint/classification/best_cls.pt"
fi

echo ""
echo "===== Done ====="
