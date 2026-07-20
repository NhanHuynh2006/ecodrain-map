# -*- coding: utf-8 -*-
"""
EcoDrain Map - Tải dataset từ Roboflow rồi remap về 3 class chuẩn
================================================================
Cần Roboflow API key MIỄN PHÍ:
  1. Tạo tài khoản https://roboflow.com (free)
  2. Settings → API Keys → copy "Private API Key"
  3. Chạy:  ROBOFLOW_API_KEY=xxxx python data/download_datasets.py

Script tải các dataset công khai (Nguồn A) về data/raw/, format YOLOv8.
Sau đó chạy tiếp:  python data/merge_datasets.py   (đã tự điền SOURCES bên dưới).
"""

import os
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# (workspace, project, phiên bản None=mới nhất, ý_nghĩa_class_gốc -> class chuẩn)
# class chuẩn: 0=floating_trash, 1=drain, 2=trash_pile
# LƯU Ý: mỗi dataset có bộ class riêng; sau khi tải, MỞ file data.yaml của nó để
# biết id nào là gì rồi điền remap trong merge_datasets.py cho chính xác.
DATASETS = [
    # --- RÁC ---
    ("projectverba", "yolo-waste-detection"),
    ("mohamed-traore-2ekkp", "taco-trash-annotations-in-context"),
    ("chinatele", "waste-in-water"),
    ("waterqualityprediction", "floating-trash-detection"),
    ("image-labelling-bevoh", "water-surface-trash-detector"),
    # --- CỐNG MẶT ĐƯỜNG ---
    ("new-workspace-zyqyt", "storm-drain-model"),
]


def main():
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        print("❌ Chưa có ROBOFLOW_API_KEY. Chạy: ROBOFLOW_API_KEY=xxxx python data/download_datasets.py")
        sys.exit(1)
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Cài thư viện: pip install roboflow")
        sys.exit(1)

    rf = Roboflow(api_key=key)
    for ws, proj in DATASETS:
        try:
            project = rf.workspace(ws).project(proj)
            versions = project.versions()
            if not versions:
                print(f"⚠️  {ws}/{proj}: không có version, bỏ qua.")
                continue
            ver = versions[0]  # phiên bản mới nhất
            dst = RAW / proj
            print(f"⬇️  Tải {ws}/{proj} (v{ver.version}) -> {dst}")
            ver.download("yolov8", location=str(dst))
        except Exception as e:  # noqa: BLE001
            print(f"⚠️  Lỗi tải {ws}/{proj}: {e}")

    print("\n✅ Xong. Bây giờ MỞ data/merge_datasets.py, kiểm tra remap class cho khớp")
    print("   (đọc data.yaml trong từng thư mục data/raw/*), rồi chạy: python data/merge_datasets.py")


if __name__ == "__main__":
    main()
