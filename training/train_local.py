# -*- coding: utf-8 -*-
"""
EcoDrain Map - Train YOLO26n NGAY TRÊN MÁY (GPU) rồi gắn thẳng vào backend
=========================================================================
Dùng khi máy có GPU (như RTX 4060 ở đây). Không cần Colab.

Điều kiện:
  - Đã có data/dataset.yaml (chạy download_datasets.py + merge_datasets.py trước)
  - Đã cài: pip install ultralytics

Chạy:  python training/train_local.py
Kết quả: tự copy best.onnx -> backend/model/best.onnx (backend tự tắt mock khi restart).
"""

import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "dataset.yaml"
MODEL_DIR = ROOT / "backend" / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Tham số train (giảm epochs nếu muốn nhanh)
EPOCHS = 100
IMGSZ = 640
BATCH = 16
BASE_MODEL = "yolo26n.pt"   # nếu tải không được, đổi 'yolov8n.pt'


def main():
    if not DATA_YAML.exists():
        print(f"❌ Chưa thấy {DATA_YAML}. Chạy download_datasets.py + merge_datasets.py trước.")
        return

    try:
        model = YOLO(BASE_MODEL)
    except Exception:  # noqa: BLE001
        print(f"Không tải được {BASE_MODEL}, dùng yolov8n.pt")
        model = YOLO("yolov8n.pt")

    # Train (ultralytics tự dùng GPU nếu có CUDA)
    model.train(
        data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
        patience=20, project=str(ROOT / "training" / "runs"), name="ecodrain",
    )

    # Đánh giá trên test
    metrics = model.val(data=str(DATA_YAML), split="test")
    print("mAP50:", metrics.box.map50, "| mAP50-95:", metrics.box.map)

    # Xuất ONNX + copy vào backend
    onnx_path = Path(model.export(format="onnx", opset=12))
    dst = MODEL_DIR / "best.onnx"
    shutil.copy(onnx_path, dst)
    # copy cả best.pt
    best_pt = Path(model.trainer.best) if hasattr(model, "trainer") else None
    if best_pt and best_pt.exists():
        shutil.copy(best_pt, MODEL_DIR / "best.pt")
    print(f"\n✅ Đã copy model -> {dst}")
    print("   Restart backend (uvicorn) là tự dùng model thật, tắt mock.")


if __name__ == "__main__":
    main()
