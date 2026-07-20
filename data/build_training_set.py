# -*- coding: utf-8 -*-
"""
Gộp dataset -> data/merged, remap về 3 class chuẩn, TÔN TRỌNG split gốc (không rò rỉ train/val).
- remap: số nguyên (mọi class gốc -> class đó) hoặc dict {id_gốc: class_chuẩn} (id không có -> bỏ).
- cap: giới hạn số ảnh TRAIN mỗi nguồn (None = hết).
- oversample: nhân bản ảnh TRAIN để tăng trọng số (chỉ train, không đụng val/test -> không rò rỉ).
Sinh data/dataset.yaml + in thống kê class + phân bố 3 mức tắc.
"""
import csv, random, shutil
from collections import Counter
from pathlib import Path
from PIL import Image

random.seed(42)
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "merged"
STD = ["floating_trash", "drain", "trash_pile"]
FLOAT, DRAIN, PILE = 0, 1, 2
PARTIAL, BLOCKED = 20, 60
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# tên split trong nguồn Roboflow -> split của mình
SRC_SPLITS = {"train": "train", "valid": "val", "test": "test"}

# (thư mục nguồn, remap, cap_train, oversample_train, resplit)
# resplit = None -> dùng split gốc của nguồn (tránh rò rỉ do augment);
#           (tr,va,te) -> gộp hết rồi chia lại theo tỉ lệ (chỉ dùng khi nguồn KHÔNG augment).
SOURCES = [
    ("floating-trash-detection", FLOAT, None, 1, None),
    ("waste-in-water", FLOAT, None, 1, None),
    ("yolo-waste-detection", FLOAT, 3000, 1, None),   # cap để rác chung không lấn át
    ("taco-trash-annotations-in-context", PILE, None, 1, None),
    ("storm-drain-model", DRAIN, None, 1, None),
    # === Nguồn B: team tự chụp (VN thật) — team_aic có sẵn cả cống lẫn rác trên 1 ảnh ===
    # names=['drain','trash'] -> 0=drain, 1=trash. KHÔNG augment nên chia lại 80/10/10 để train nhiều hơn.
    # Nhân 3 ở train để tăng trọng số miền VN.
    ("team_aic", {0: DRAIN, 1: FLOAT}, None, 3, (0.8, 0.1, 0.1)),
    # LƯU Ý: team_extra ('full'/'half') là CÙNG ảnh team_aic, chỉ gán mức che -> BỎ (tránh trùng/rò rỉ).
]


def read_label(p: Path):
    rows = []
    for line in p.read_text().splitlines():
        s = line.split()
        if len(s) >= 5:
            rows.append((int(float(s[0])), float(s[1]), float(s[2]), float(s[3]), float(s[4])))
    return rows


def remap_rows(rows, remap):
    out = []
    for (c, cx, cy, w, h) in rows:
        if isinstance(remap, dict):
            if c in remap:
                out.append((remap[c], cx, cy, w, h))
        else:
            out.append((remap, cx, cy, w, h))
    return out


def pairs_in(split_dir: Path):
    """Cặp (ảnh, nhãn) trong 1 thư mục split (có images/ + labels/)."""
    res = []
    img_dir = split_dir / "images"
    if not img_dir.exists():
        return res
    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXTS:
            continue
        label = split_dir / "labels" / (img.stem + ".txt")
        if label.exists():
            res.append((img, label))
    return res


def to_xyxy(box, iw, ih):
    _, cx, cy, w, h = box
    return ((cx-w/2)*iw, (cy-h/2)*ih, (cx+w/2)*iw, (cy+h/2)*ih)


def coverage(drain, trash):
    dx1, dy1, dx2, dy2 = drain
    da = max(0, dx2-dx1) * max(0, dy2-dy1)
    if da <= 0:
        return 0.0
    inter = 0.0
    for tx1, ty1, tx2, ty2 in trash:
        ix1, iy1, ix2, iy2 = max(dx1,tx1), max(dy1,ty1), min(dx2,tx2), min(dy2,ty2)
        if ix2 > ix1 and iy2 > iy1:
            inter += (ix2-ix1)*(iy2-iy1)
    return min(100.0, 100.0*inter/da)


def clog(pct):
    return "clear" if pct < PARTIAL else ("partial" if pct <= BLOCKED else "blocked")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        (OUT/s/"images").mkdir(parents=True, exist_ok=True)
        (OUT/s/"labels").mkdir(parents=True, exist_ok=True)

    cls_cnt = Counter(); img_cls = Counter(); clog_cnt = Counter(); clog_rows = []
    split_cnt = Counter()
    gid = 0

    for name, remap, cap_train, oversample, resplit in SOURCES:
        src = RAW / name
        if not src.exists():
            print(f"⚠️  bỏ qua {name} (không có)"); continue
        # Gom pairs theo split đích
        if resplit:
            allp = []
            for sp in SRC_SPLITS:
                allp += pairs_in(src / sp)
            if not allp:
                allp = pairs_in(src)
            random.shuffle(allp)
            n = len(allp); ntr = int(n*resplit[0]); nva = int(n*resplit[1])
            split_pairs = {"train": allp[:ntr], "val": allp[ntr:ntr+nva], "test": allp[ntr+nva:]}
        else:
            split_pairs = {"train": [], "val": [], "test": []}
            for src_split, our_split in SRC_SPLITS.items():
                split_pairs[our_split] += pairs_in(src / src_split)
            if not any(split_pairs.values()):
                split_pairs["train"] = pairs_in(src)
        per_src = 0
        for our_split, pairs in split_pairs.items():
            if not pairs:
                continue
            random.shuffle(pairs)
            if our_split == "train" and cap_train:
                pairs = pairs[:cap_train]
            reps = oversample if our_split == "train" else 1
            for img, label in pairs:
                rows = remap_rows(read_label(label), remap)
                if not rows:
                    continue
                for rep in range(reps):
                    stem = f"{gid:06d}"; gid += 1
                    shutil.copy(img, OUT/our_split/"images"/(stem+img.suffix.lower()))
                    (OUT/our_split/"labels"/(stem+".txt")).write_text(
                        "\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c,cx,cy,w,h in rows))
                    split_cnt[our_split] += 1; per_src += 1
                    seen = set()
                    for (c,*_r) in rows:
                        cls_cnt[c] += 1; seen.add(c)
                    for c in seen:
                        img_cls[c] += 1
                    # phân bố mức tắc (chỉ tính 1 lần cho bản gốc, tránh nhân đôi thống kê)
                    if rep == 0:
                        try:
                            with Image.open(img) as im: iw, ih = im.size
                        except Exception:
                            continue
                        drains = [r for r in rows if r[0] == DRAIN]
                        trash = [to_xyxy(r, iw, ih) for r in rows if r[0] in (FLOAT, PILE)]
                        for dr in drains:
                            pct = coverage(to_xyxy(dr, iw, ih), trash); lvl = clog(pct)
                            clog_cnt[lvl] += 1
                            clog_rows.append([stem, our_split, round(pct,1), lvl])
        print(f"• {name}: +{per_src} ảnh (remap={remap}, oversample={oversample})")

    with open(OUT/"clog_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image","split","coverage_pct","clog_level"]); w.writerows(clog_rows)
    (ROOT/"dataset.yaml").write_text(
        f"path: {OUT.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(STD)}\nnames: {STD}\n", encoding="utf-8")

    tot = sum(split_cnt.values())
    print("="*54)
    print(f"Tổng {tot} ảnh | train={split_cnt['train']} val={split_cnt['val']} test={split_cnt['test']}")
    for cid, nm in enumerate(STD):
        flag = "  ⚠️<100" if cls_cnt[cid] < 100 else ""
        print(f"  [{cid}] {nm:15s}: {cls_cnt[cid]:6d} box | {img_cls[cid]} ảnh{flag}")
    print("Phân bố 3 mức tắc (ảnh có cả cống+rác):")
    for lvl in ("clear","partial","blocked"):
        print(f"  {lvl:8s}: {clog_cnt[lvl]}")
    print("✅ dataset.yaml đã tạo.")


if __name__ == "__main__":
    main()
