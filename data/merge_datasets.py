# -*- coding: utf-8 -*-
"""
EcoDrain Map - Hợp nhất dữ liệu (Nguồn A + Nguồn B) về 3 class chuẩn
====================================================================
Việc script này làm:
  1. Gộp nhiều folder YOLO-format (từ Roboflow / tự chụp) vào 1 dataset chung
  2. Remap class ID của từng nguồn -> 3 class chuẩn: 0=floating_trash, 1=drain, 2=trash_pile
  3. TỰ TÍNH % rác che miệng cống (chồng lấp bounding box) -> gán 1 trong 3 mức tắc
  4. Chia train/val/test = 70/20/10
  5. Sinh file dataset.yaml cho ultralytics
  6. In thống kê số ảnh/instance mỗi class + phân bố 3 mức tắc,
     cảnh báo class/mức < 100 mẫu (đặc biệt 'drain' và mức 'tắc nặng')

CÁCH DÙNG:
  - Sửa danh sách SOURCES bên dưới: mỗi nguồn trỏ tới thư mục đã export YOLO,
    kèm bảng remap class-id-gốc -> class chuẩn (0/1/2).
  - Chạy:  python data/merge_datasets.py
  - Kết quả nằm trong  data/merged/  và  data/dataset.yaml
"""

import csv
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# CẤU HÌNH
# ---------------------------------------------------------------------------
random.seed(42)

# 3 class chuẩn của dự án (thứ tự = class id)
STD_CLASSES = ["floating_trash", "drain", "trash_pile"]
FLOATING, DRAIN, PILE = 0, 1, 2

# Ngưỡng phân 3 mức tắc (phải TRÙNG với data/config.json)
PARTIAL_PCT, BLOCKED_PCT = 20, 60

ROOT = Path(__file__).resolve().parent          # thư mục data/
OUT_DIR = ROOT / "merged"                        # dataset hợp nhất
SPLIT = {"train": 0.70, "val": 0.20, "test": 0.10}

# ---------------------------------------------------------------------------
# KHAI BÁO CÁC NGUỒN DỮ LIỆU
# ---------------------------------------------------------------------------
# Mỗi nguồn: 'path' = thư mục export YOLO (có thể chứa train/valid/test),
#            'remap' = { class_id_gốc : class_id_chuẩn }.
# Class id gốc nào KHÔNG có trong remap sẽ bị BỎ (không đưa vào dataset).
#
# >>> HỌC SINH SỬA PHẦN NÀY cho khớp dataset đã tải <<<
SOURCES = [
    # Ví dụ - Nguồn A (rác): mọi class rác gộp về floating_trash
    # {"path": "data/raw/yolo-waste-detection", "remap": {0: FLOATING}},

    # Ví dụ - Nguồn A (cống): storm drain -> drain
    # {"path": "data/raw/storm-drain-model", "remap": {0: DRAIN}},

    # Ví dụ - Nguồn B (tự chụp): đã kéo 3 class đúng thứ tự chuẩn
    # {"path": "data/raw/ecodrain-selfshot", "remap": {0: FLOATING, 1: DRAIN, 2: PILE}},
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# HÀM PHỤ
# ---------------------------------------------------------------------------
def find_pairs(src_dir: Path):
    """Tìm mọi cặp (ảnh, file nhãn) trong một thư mục export YOLO (đệ quy)."""
    pairs = []
    for img in src_dir.rglob("*"):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        # nhãn YOLO nằm ở .../labels/<tên>.txt song song với .../images/<tên>.<ext>
        label = Path(str(img.parent).replace("images", "labels")) / (img.stem + ".txt")
        if label.exists():
            pairs.append((img, label))
    return pairs


def read_yolo_label(path: Path):
    """Đọc file nhãn YOLO -> list (cls, cx, cy, w, h) chuẩn hoá 0..1."""
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        rows.append((cls, cx, cy, w, h))
    return rows


def yolo_to_xyxy(box, iw, ih):
    """(cx,cy,w,h chuẩn hoá) -> (x1,y1,x2,y2) pixel."""
    _, cx, cy, w, h = box
    x1 = (cx - w / 2) * iw
    y1 = (cy - h / 2) * ih
    x2 = (cx + w / 2) * iw
    y2 = (cy + h / 2) * ih
    return x1, y1, x2, y2


def coverage_percent(drain_xyxy, trash_xyxy_list):
    """% diện tích miệng cống bị rác chồng lấp (đơn giản: tổng vùng giao / diện tích cống,
    có kẹp không cho vượt 100%). Đủ dùng để gán nhãn tự động."""
    dx1, dy1, dx2, dy2 = drain_xyxy
    darea = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)
    if darea <= 0:
        return 0.0
    inter = 0.0
    for tx1, ty1, tx2, ty2 in trash_xyxy_list:
        ix1, iy1 = max(dx1, tx1), max(dy1, ty1)
        ix2, iy2 = min(dx2, tx2), min(dy2, ty2)
        if ix2 > ix1 and iy2 > iy1:
            inter += (ix2 - ix1) * (iy2 - iy1)
    return min(100.0, 100.0 * inter / darea)


def clog_level(pct):
    if pct < PARTIAL_PCT:
        return "clear"
    if pct <= BLOCKED_PCT:
        return "partial"
    return "blocked"


# ---------------------------------------------------------------------------
# CHÍNH
# ---------------------------------------------------------------------------
def main():
    if not SOURCES:
        print("⚠️  Chưa khai báo nguồn nào trong biến SOURCES.")
        print("   Hãy mở data/merge_datasets.py, bỏ chú thích các dòng ví dụ và sửa đường dẫn.")
        return

    # 1) Thu thập toàn bộ cặp ảnh-nhãn từ mọi nguồn, kèm bảng remap của nguồn đó
    all_items = []  # (img_path, label_rows_remapped)
    for src in SOURCES:
        src_dir = Path(src["path"])
        if not src_dir.is_absolute():
            src_dir = ROOT.parent / src_dir  # tương đối so với gốc dự án
        remap = src["remap"]
        pairs = find_pairs(src_dir)
        print(f"• Nguồn {src_dir}: {len(pairs)} ảnh có nhãn")
        for img, label in pairs:
            rows = []
            for r in read_yolo_label(label):
                if r[0] in remap:
                    rows.append((remap[r[0]], *r[1:]))  # đổi class id
            if rows:  # chỉ giữ ảnh còn ít nhất 1 nhãn hợp lệ
                all_items.append((img, rows))

    if not all_items:
        print("❌ Không tìm thấy ảnh-nhãn hợp lệ. Kiểm tra lại đường dẫn / remap.")
        return

    print(f"\nTổng cộng: {len(all_items)} ảnh hợp lệ sau remap.\n")

    # 2) Chuẩn bị thư mục output
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in SPLIT:
        (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    # 3) Xáo trộn + chia train/val/test
    random.shuffle(all_items)
    n = len(all_items)
    n_train = int(n * SPLIT["train"])
    n_val = int(n * SPLIT["val"])
    assign = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)

    # 4) Copy + ghi nhãn remap; đồng thời thống kê + tính mức tắc
    cls_counter = Counter()          # số instance mỗi class
    img_per_class = Counter()        # số ảnh có xuất hiện class
    clog_counter = Counter()         # phân bố 3 mức tắc (theo từng cống)
    clog_rows = []                   # ghi CSV nhãn tắc tự động

    for idx, (img_path, rows) in enumerate(all_items):
        split = assign[idx]
        stem = f"{idx:06d}"
        dst_img = OUT_DIR / split / "images" / (stem + img_path.suffix.lower())
        dst_lbl = OUT_DIR / split / "labels" / (stem + ".txt")
        shutil.copy(img_path, dst_img)

        # ghi nhãn YOLO đã remap
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for (c, cx, cy, w, h) in rows]
        dst_lbl.write_text("\n".join(lines))

        # thống kê class
        classes_here = set()
        for (c, *_rest) in rows:
            cls_counter[c] += 1
            classes_here.add(c)
        for c in classes_here:
            img_per_class[c] += 1

        # tính mức tắc cho từng cống trong ảnh (tự động)
        try:
            with Image.open(img_path) as im:
                iw, ih = im.size
        except Exception:
            continue
        drains = [r for r in rows if r[0] == DRAIN]
        trash = [yolo_to_xyxy(r, iw, ih) for r in rows if r[0] in (FLOATING, PILE)]
        for dr in drains:
            pct = coverage_percent(yolo_to_xyxy(dr, iw, ih), trash)
            lvl = clog_level(pct)
            clog_counter[lvl] += 1
            clog_rows.append([dst_img.name, split, round(pct, 1), lvl])

    # 5) Ghi CSV nhãn tắc tự động
    csv_path = OUT_DIR / "clog_labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "coverage_pct", "clog_level"])
        w.writerows(clog_rows)

    # 6) Sinh dataset.yaml
    yaml_path = ROOT / "dataset.yaml"
    yaml_path.write_text(
        "# Tự sinh bởi merge_datasets.py\n"
        f"path: {OUT_DIR.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"nc: {len(STD_CLASSES)}\n"
        f"names: {STD_CLASSES}\n",
        encoding="utf-8",
    )

    # 7) In thống kê + cảnh báo
    print("=" * 56)
    print("THỐNG KÊ DATASET HỢP NHẤT")
    print("=" * 56)
    print(f"Tổng ảnh: {n}  |  train={n_train}  val={n_val}  test={n - n_train - n_val}")
    print("\nSố instance mỗi class:")
    for cid, name in enumerate(STD_CLASSES):
        cnt = cls_counter[cid]
        flag = "  ⚠️ < 100 mẫu!" if cnt < 100 else ""
        print(f"  [{cid}] {name:15s}: {cnt:6d} instance | {img_per_class[cid]} ảnh{flag}")

    print("\nPhân bố 3 mức tắc (theo từng cống):")
    for lvl, vi in [("clear", "🟢 không tắc"), ("partial", "🟡 tắc nhẹ"), ("blocked", "🔴 tắc nặng")]:
        cnt = clog_counter[lvl]
        flag = "  ⚠️ < 100 mẫu!" if cnt < 100 else ""
        print(f"  {vi:14s}: {cnt:6d}{flag}")

    if cls_counter[DRAIN] < 100:
        print("\n⚠️  CẢNH BÁO: class 'drain' ít mẫu — nên bổ sung ảnh cống (Nguồn A/B).")
    if clog_counter["blocked"] < 100:
        print("⚠️  CẢNH BÁO: mức 'tắc nặng' ít mẫu — Nguồn B nên chụp thêm ca cống bị che nặng.")

    print(f"\n✅ Xong. Dataset: {OUT_DIR}")
    print(f"✅ dataset.yaml: {yaml_path}")
    print(f"✅ Nhãn tắc tự động: {csv_path}")


if __name__ == "__main__":
    main()
