"""
YOLOv8 detection training for oracle bone script characters.
Trains on data converted by prepare_data.py (YOLO format in ./processed_data/).
"""
from ultralytics import YOLO
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")

PRECISION_TARGET = 0.85


def precision_monitor(trainer):
    """Stop training when precision >= target."""
    if trainer.metrics is not None and 'metrics/precision(B)' in trainer.metrics:
        p = trainer.metrics['metrics/precision(B)']
        if p >= PRECISION_TARGET:
            print(f"  *** Precision {p:.4f} >= {PRECISION_TARGET}, stopping! ***")
            trainer.stop = True


model = YOLO('yolov8m.pt')  # or load from checkpoint: YOLO('checkpoint/detection/best_yolo.pt')
model.add_callback('on_fit_epoch_end', precision_monitor)

results = model.train(
    data='./processed_data/data.yaml',
    epochs=200,
    imgsz=1280,
    batch=8,
    device=0,
    project='./runs/train',
    name='ancient_char_det',
    exist_ok=True,
    amp=True,
    workers=4,
    lr0=0.001,
    cos_lr=True,
    close_mosaic=5,
    val=True,
    plots=True,
    verbose=True,
    patience=50,
    optimizer='AdamW',
)

# Export best model
import shutil
best_pt = f"{results.save_dir}/weights/best.pt"
shutil.copy(best_pt, "./checkpoint/detection/best_yolo.pt")
print(f"Best model saved to ./checkpoint/detection/best_yolo.pt")
