# -*- coding: utf-8 -*-
"""
EcoDrain Map - Backend API (FastAPI)
=====================================
Hệ thống có 2 CHỨC NĂNG:

  (1) GIÁM SÁT CAMERA (tự động, liên tục):
      Đăng ký camera đặt ở gần cống/kênh (loại 'demo' mô phỏng, hoặc 'snapshot'
      lấy ảnh từ URL camera công khai). Backend chạy vòng lặp nền, cứ vài giây
      tự lấy 1 khung hình -> AI phân tích -> tính rác + mức tắc cống + NGUY CƠ NGẬP
      -> tự "chấm" trạng thái lên bản đồ (đỏ = nguy cơ cao) để đội đi dọn.

  (2) BÁO CÁO BẰNG ẢNH (người dân chủ động):
      Người dân/học sinh chụp ảnh + GPS gửi lên -> AI phân tích -> lưu điểm báo cáo.

Có CHẾ ĐỘ MOCK: chưa có model vẫn chạy được (trả kết quả mô phỏng) để dựng/test web.

Chạy:  uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000  (từ thư mục gốc dự án)
"""

import asyncio
import base64
import io
import json
import random
import sqlite3
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 1. ĐƯỜNG DẪN & CẤU HÌNH
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "data" / "config.json"
UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"
DB_PATH = PROJECT_ROOT / "backend" / "reports.db"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    """Đọc file config.json. Thiếu thì dùng mặc định an toàn."""
    defaults = {
        "model_path": "backend/model/best.onnx",
        "confidence_threshold": 0.4,
        "clog_thresholds": {"partial": 20, "blocked": 60},
        "class_names": ["floating_trash", "drain", "trash_pile"],
        "around_drain_radius_px": 60,
        "mock_mode_if_no_model": True,
        "monitor_interval_sec": 20,      # chu kỳ camera tự phân tích (giây)
        "seed_demo_cameras": True,       # tự tạo vài camera demo khi DB trống
    }
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            defaults.update(json.load(f))
    return defaults


CONFIG = load_config()
CLASS_NAMES = CONFIG["class_names"]

# ---------------------------------------------------------------------------
# 2. DATABASE (SQLite)
# ---------------------------------------------------------------------------

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Tạo bảng reports + cameras nếu chưa có; tự thêm cột thiếu (migration nhẹ)."""
    conn = get_db()
    # Bảng báo cáo của người dân (chức năng 2)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT    NOT NULL,
            latitude        REAL    NOT NULL,
            longitude       REAL    NOT NULL,
            n_floating_trash INTEGER DEFAULT 0,
            n_trash_pile    INTEGER DEFAULT 0,
            has_drain       INTEGER DEFAULT 0,
            clog_level      TEXT,
            coverage_pct    REAL    DEFAULT 0,
            image_path      TEXT,
            reporter_role   TEXT    DEFAULT 'citizen',
            status          TEXT    DEFAULT 'pending',
            source          TEXT    DEFAULT 'citizen'   -- citizen / camera
        )
        """
    )
    # Bảng camera giám sát (chức năng 1) - giữ trạng thái MỚI NHẤT của mỗi camera
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cameras (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            name             TEXT,
            latitude         REAL,
            longitude        REAL,
            source_type      TEXT,     -- 'demo' | 'snapshot'
            source_url       TEXT,     -- URL ảnh (nếu snapshot)
            active           INTEGER DEFAULT 1,
            created_at       TEXT,
            last_checked     TEXT,
            last_trash_count INTEGER DEFAULT 0,
            last_clog_level  TEXT,
            last_coverage_pct REAL DEFAULT 0,
            last_has_drain   INTEGER DEFAULT 0,
            last_flood_risk  TEXT,     -- low / medium / high
            last_image_path  TEXT,
            last_error       TEXT
        )
        """
    )
    # migration: thêm cột source cho reports nếu DB cũ chưa có
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(reports)").fetchall()]
    if "source" not in cols:
        conn.execute("ALTER TABLE reports ADD COLUMN source TEXT DEFAULT 'citizen'")
    conn.commit()
    conn.close()


def seed_demo_cameras():
    """Tạo sẵn vài camera DEMO quanh TP.HCM để bản đồ có dữ liệu ngay khi mở."""
    if not CONFIG.get("seed_demo_cameras", True):
        return
    conn = get_db()
    n = conn.execute("SELECT COUNT(*) c FROM cameras").fetchone()["c"]
    if n == 0:
        demo = [
            ("Camera Kênh Nhiêu Lộc", 10.7908, 106.6820),
            ("Camera Cống Bến Nghé", 10.7690, 106.7040),
            ("Camera Rạch Xuyên Tâm", 10.8020, 106.7100),
        ]
        now = datetime.now().isoformat(timespec="seconds")
        for name, lat, lng in demo:
            conn.execute(
                "INSERT INTO cameras (name, latitude, longitude, source_type, source_url, active, created_at) "
                "VALUES (?,?,?,?,?,1,?)",
                (name, lat, lng, "demo", None, now),
            )
        conn.commit()
        print(f"[Seed] Đã tạo {len(demo)} camera demo.")
    conn.close()


# ---------------------------------------------------------------------------
# 3. AI DETECTOR - model thật hoặc MOCK
# ---------------------------------------------------------------------------

class Detector:
    def __init__(self, config: dict):
        self.config = config
        self.conf = config["confidence_threshold"]
        mp = Path(config["model_path"])
        self.model_path = mp if mp.is_absolute() else (PROJECT_ROOT / mp)
        self.model = None
        self.mock = True
        if self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
                self.mock = False
                print(f"[Detector] Đã nạp model thật: {self.model_path}")
            except Exception as e:  # noqa: BLE001
                print(f"[Detector] Lỗi nạp model ({e}) -> MOCK.")
        else:
            print(f"[Detector] Không thấy model tại {self.model_path} -> CHẾ ĐỘ MOCK.")

    def detect(self, img: Image.Image) -> List[dict]:
        if self.mock or self.model is None:
            return self._detect_mock(img)
        return self._detect_real(img)

    def _detect_real(self, img: Image.Image) -> List[dict]:
        results = self.model.predict(np.array(img), conf=self.conf, verbose=False)
        dets = []
        for b in results[0].boxes:
            cls_id = int(b.cls[0])
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
            dets.append({"cls": name, "conf": float(b.conf[0]), "box": [x1, y1, x2, y2]})
        return dets

    def _detect_mock(self, img: Image.Image) -> List[dict]:
        w, h = img.size
        dets: List[dict] = []
        for _ in range(random.randint(2, 6)):
            bw, bh = random.uniform(0.05, 0.15) * w, random.uniform(0.05, 0.15) * h
            x1 = random.uniform(0, w - bw); y1 = random.uniform(0, h - bh)
            dets.append({"cls": "floating_trash", "conf": round(random.uniform(0.45, 0.9), 2),
                         "box": [x1, y1, x1 + bw, y1 + bh]})
        if random.random() < 0.6:
            dw, dh = random.uniform(0.2, 0.35) * w, random.uniform(0.2, 0.35) * h
            dx1 = random.uniform(0, w - dw); dy1 = random.uniform(0, h - dh)
            dets.append({"cls": "drain", "conf": round(random.uniform(0.5, 0.9), 2),
                         "box": [dx1, dy1, dx1 + dw, dy1 + dh]})
            cover_ratio = random.uniform(0.0, 0.85)
            if cover_ratio > 0.05:
                pw = dw * cover_ratio
                px1 = dx1 + (random.uniform(0, dw - pw) if dw > pw else 0)
                dets.append({"cls": "trash_pile", "conf": round(random.uniform(0.45, 0.85), 2),
                             "box": [px1, dy1, px1 + pw, dy1 + dh]})
        return dets


detector: Optional[Detector] = None


# ---------------------------------------------------------------------------
# 4. TÍNH % CHE PHỦ + PHÂN 3 MỨC TẮC + NGUY CƠ NGẬP
# ---------------------------------------------------------------------------

def _clamp_box(box, w, h):
    x1, y1, x2, y2 = box
    return [max(0, min(w, x1)), max(0, min(h, y1)), max(0, min(w, x2)), max(0, min(h, y2))]


def coverage_percent(drain_box, trash_boxes, img_size) -> float:
    w, h = img_size
    dx1, dy1, dx2, dy2 = [int(round(v)) for v in _clamp_box(drain_box, w, h)]
    dw, dh = dx2 - dx1, dy2 - dy1
    if dw <= 0 or dh <= 0:
        return 0.0
    mask = np.zeros((dh, dw), dtype=bool)
    for tb in trash_boxes:
        tx1, ty1, tx2, ty2 = _clamp_box(tb, w, h)
        ix1, iy1 = max(dx1, tx1), max(dy1, ty1)
        ix2, iy2 = min(dx2, tx2), min(dy2, ty2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        mask[int(iy1 - dy1):int(iy2 - dy1), int(ix1 - dx1):int(ix2 - dx1)] = True
    total = float(dw * dh)
    return round(100.0 * float(mask.sum()) / total, 1) if total > 0 else 0.0


def clog_level_from_pct(pct: float) -> str:
    partial = CONFIG["clog_thresholds"]["partial"]
    blocked = CONFIG["clog_thresholds"]["blocked"]
    if pct < partial:
        return "clear"
    if pct <= blocked:
        return "partial"
    return "blocked"


def flood_risk(clog_level: Optional[str], trash_count: int, has_drain: bool) -> str:
    """
    Ước lượng NGUY CƠ NGẬP tại điểm camera từ mức tắc cống + mật độ rác.
    (Suy luận từ ảnh, không đo mực nước thật - nêu rõ trong báo cáo.)
    """
    if has_drain and clog_level == "blocked":
        return "high"      # cống tắc nặng -> nước khó thoát -> dễ ngập
    if clog_level == "partial" or trash_count >= 6:
        return "medium"
    return "low"


def analyze_image(img: Image.Image):
    """Chạy AI trên 1 ảnh -> trả về (dets, số liệu tổng hợp)."""
    w, h = img.size
    dets = detector.detect(img)
    n_floating = sum(1 for d in dets if d["cls"] == "floating_trash")
    n_pile = sum(1 for d in dets if d["cls"] == "trash_pile")
    trash_boxes = [d["box"] for d in dets if d["cls"] in ("floating_trash", "trash_pile")]
    drains = [d for d in dets if d["cls"] == "drain"]
    has_drain = len(drains) > 0
    coverage, clog = 0.0, None
    if has_drain:
        coverage = max((coverage_percent(dr["box"], trash_boxes, (w, h)) for dr in drains), default=0.0)
        clog = clog_level_from_pct(coverage)
    trash_total = n_floating + n_pile
    return {
        "dets": dets, "n_floating": n_floating, "n_pile": n_pile,
        "trash_total": trash_total, "has_drain": has_drain,
        "coverage": coverage, "clog": clog,
        "flood_risk": flood_risk(clog, trash_total, has_drain),
    }


# ---------------------------------------------------------------------------
# 5. VẼ BOX + LƯU ẢNH
# ---------------------------------------------------------------------------
BOX_COLORS = {"floating_trash": (255, 165, 0), "trash_pile": (220, 20, 60), "drain": (30, 144, 255)}


def draw_detections(img: Image.Image, dets: List[dict]) -> Image.Image:
    img = img.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:  # noqa: BLE001
        font = None
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        color = BOX_COLORS.get(d["cls"], (0, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 2, max(0, y1 - 12)), f'{d["cls"]} {d["conf"]:.2f}', fill=color, font=font)
    return img


def img_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# 6. CHỨC NĂNG 1 - GIÁM SÁT CAMERA
# ---------------------------------------------------------------------------

# Kho ảnh THẬT (kênh/rác/cống) để camera demo phát lại như 1 luồng video
DEMO_FEED_DIR = PROJECT_ROOT / "backend" / "demo_feeds"
_demo_feed_files = sorted(
    [p for p in DEMO_FEED_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
) if DEMO_FEED_DIR.exists() else []
_demo_counter: dict = {}   # mỗi camera xoay vòng qua các ảnh (giả lập khung hình thay đổi)


def _demo_frame(cam_id: int = 0) -> Image.Image:
    """Lấy 1 khung hình cho camera demo = 1 ẢNH THẬT trong kho, xoay vòng theo thời gian."""
    if _demo_feed_files:
        idx = _demo_counter.get(cam_id, cam_id) % len(_demo_feed_files)
        _demo_counter[cam_id] = idx + 1
        try:
            return Image.open(_demo_feed_files[idx]).convert("RGB")
        except Exception:  # noqa: BLE001
            pass
    # Dự phòng: nếu kho ảnh trống thì tạo khung nền đơn giản
    return Image.new("RGB", (640, 480), (70, 110, 140))


def _fetch_snapshot(url: str) -> Image.Image:
    """Tải 1 ảnh từ URL camera snapshot (có timeout). Lỗi -> raise."""
    req = urllib.request.Request(url, headers={"User-Agent": "EcoDrainMap/1.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = resp.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


def analyze_camera(cam: dict):
    """Lấy 1 khung hình của camera -> phân tích -> cập nhật trạng thái mới nhất vào DB."""
    cam_id = cam["id"]
    try:
        if cam["source_type"] == "snapshot" and cam["source_url"]:
            img = _fetch_snapshot(cam["source_url"])
        else:
            img = _demo_frame(cam_id)
    except Exception as e:  # noqa: BLE001
        conn = get_db()
        conn.execute("UPDATE cameras SET last_error=?, last_checked=? WHERE id=?",
                     (f"Không lấy được ảnh: {e}", datetime.now().isoformat(timespec="seconds"), cam_id))
        conn.commit(); conn.close()
        return

    res = analyze_image(img)
    annotated = draw_detections(img, res["dets"])
    # Ghi đè 1 file cố định mỗi camera để không phình ổ đĩa
    fname = f"cam_{cam_id}.jpg"
    annotated.save(UPLOAD_DIR / fname, format="JPEG", quality=85)

    conn = get_db()
    conn.execute(
        """UPDATE cameras SET last_checked=?, last_trash_count=?, last_clog_level=?,
           last_coverage_pct=?, last_has_drain=?, last_flood_risk=?, last_image_path=?, last_error=NULL
           WHERE id=?""",
        (
            datetime.now().isoformat(timespec="seconds"), res["trash_total"], res["clog"],
            res["coverage"], int(res["has_drain"]), res["flood_risk"],
            f"uploads/{fname}", cam_id,
        ),
    )
    conn.commit(); conn.close()


async def monitor_loop():
    """Vòng lặp nền: cứ mỗi 'monitor_interval_sec' giây, phân tích tất cả camera đang bật."""
    interval = int(CONFIG.get("monitor_interval_sec", 20))
    await asyncio.sleep(2)  # chờ app khởi động xong
    while True:
        try:
            conn = get_db()
            cams = [dict(r) for r in conn.execute("SELECT * FROM cameras WHERE active=1").fetchall()]
            conn.close()
            for cam in cams:
                await asyncio.to_thread(analyze_camera, cam)  # không chặn event loop
        except Exception as e:  # noqa: BLE001
            print("[monitor] lỗi:", e)
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# 7. FASTAPI APP
# ---------------------------------------------------------------------------
app = FastAPI(title="EcoDrain Map API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def _startup():
    global detector
    init_db()
    detector = Detector(CONFIG)
    seed_demo_cameras()
    asyncio.create_task(monitor_loop())  # khởi động giám sát camera nền


def decode_base64_image(data: str) -> Image.Image:
    try:
        if "," in data and data.strip().startswith("data:"):
            data = data.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Ảnh không hợp lệ hoặc bị hỏng. Vui lòng chụp lại.")


# ===== CHỨC NĂNG 2: BÁO CÁO BẰNG ẢNH =======================================
class ReportIn(BaseModel):
    image: str
    latitude: float
    longitude: float
    reporter_role: str = "citizen"


@app.post("/report")
def create_report(payload: ReportIn):
    if detector is None:
        raise HTTPException(status_code=503, detail="Hệ thống đang khởi động, thử lại sau giây lát.")
    img = decode_base64_image(payload.image)
    res = analyze_image(img)
    annotated = draw_detections(img, res["dets"])
    ts = datetime.now()
    fname = f"report_{ts.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    annotated.save(UPLOAD_DIR / fname, format="JPEG", quality=85)
    rel_path = f"uploads/{fname}"

    conn = get_db()
    cur = conn.execute(
        """INSERT INTO reports
           (timestamp, latitude, longitude, n_floating_trash, n_trash_pile,
            has_drain, clog_level, coverage_pct, image_path, reporter_role, status, source)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ts.isoformat(timespec="seconds"), payload.latitude, payload.longitude,
         res["n_floating"], res["n_pile"], int(res["has_drain"]), res["clog"], res["coverage"],
         rel_path, payload.reporter_role, "pending", "citizen"),
    )
    conn.commit(); report_id = cur.lastrowid; conn.close()

    return {
        "id": report_id, "timestamp": ts.isoformat(timespec="seconds"),
        "latitude": payload.latitude, "longitude": payload.longitude,
        "n_floating_trash": res["n_floating"], "n_trash_pile": res["n_pile"],
        "has_drain": res["has_drain"], "clog_level": res["clog"],
        "coverage_pct": res["coverage"], "flood_risk": res["flood_risk"],
        "image_annotated": img_to_base64(annotated),
        "reporter_role": payload.reporter_role, "mock": detector.mock,
    }


@app.get("/reports")
def list_reports(
    status: Optional[str] = Query(None),
    clog_level: Optional[str] = Query(None),
    since: Optional[str] = Query(None),
):
    q = "SELECT * FROM reports WHERE 1=1"; args: list = []
    if status: q += " AND status = ?"; args.append(status)
    if clog_level: q += " AND clog_level = ?"; args.append(clog_level)
    if since: q += " AND timestamp >= ?"; args.append(since)
    q += " ORDER BY timestamp DESC"
    conn = get_db(); rows = conn.execute(q, args).fetchall(); conn.close()
    return [dict(r) for r in rows]


@app.get("/heatmap")
def heatmap():
    """Điểm nóng rác = báo cáo người dân + trạng thái camera mới nhất."""
    conn = get_db()
    points = []
    for r in conn.execute("SELECT latitude, longitude, n_floating_trash, n_trash_pile FROM reports").fetchall():
        w = (r["n_floating_trash"] or 0) + (r["n_trash_pile"] or 0)
        points.append([r["latitude"], r["longitude"], w])
    for c in conn.execute("SELECT latitude, longitude, last_trash_count FROM cameras WHERE active=1").fetchall():
        if c["last_trash_count"]:
            points.append([c["latitude"], c["longitude"], c["last_trash_count"]])
    conn.close()
    return {"points": points}


class CleanIn(BaseModel):
    reporter_role: str = "citizen"


@app.patch("/report/{report_id}/clean")
def mark_cleaned(report_id: int, payload: CleanIn):
    if payload.reporter_role != "manager":
        raise HTTPException(status_code=403, detail="Chỉ cán bộ quản lý mới được đánh dấu đã dọn.")
    conn = get_db()
    if conn.execute("SELECT id FROM reports WHERE id=?", (report_id,)).fetchone() is None:
        conn.close(); raise HTTPException(status_code=404, detail="Không tìm thấy điểm báo cáo này.")
    conn.execute("UPDATE reports SET status='cleaned' WHERE id=?", (report_id,))
    conn.commit(); conn.close()
    return {"id": report_id, "status": "cleaned"}


# ===== CHỨC NĂNG 1: CAMERA GIÁM SÁT ========================================
class CameraIn(BaseModel):
    name: str
    latitude: float
    longitude: float
    source_type: str = "demo"       # 'demo' | 'snapshot'
    source_url: Optional[str] = None
    reporter_role: str = "citizen"


@app.post("/camera")
def add_camera(payload: CameraIn):
    if payload.reporter_role != "manager":
        raise HTTPException(status_code=403, detail="Chỉ cán bộ quản lý mới được thêm camera.")
    if payload.source_type not in ("demo", "snapshot"):
        raise HTTPException(status_code=400, detail="source_type phải là 'demo' hoặc 'snapshot'.")
    if payload.source_type == "snapshot" and not payload.source_url:
        raise HTTPException(status_code=400, detail="Camera snapshot cần có source_url (link ảnh).")
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO cameras (name, latitude, longitude, source_type, source_url, active, created_at) "
        "VALUES (?,?,?,?,?,1,?)",
        (payload.name, payload.latitude, payload.longitude, payload.source_type,
         payload.source_url, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit(); cam_id = cur.lastrowid
    cam = dict(conn.execute("SELECT * FROM cameras WHERE id=?", (cam_id,)).fetchone())
    conn.close()
    analyze_camera(cam)  # phân tích ngay 1 lần để có trạng thái đầu tiên
    return get_camera(cam_id)


@app.get("/cameras")
def list_cameras():
    conn = get_db(); rows = conn.execute("SELECT * FROM cameras ORDER BY id").fetchall(); conn.close()
    return [dict(r) for r in rows]


@app.get("/camera/{cam_id}")
def get_camera(cam_id: int):
    conn = get_db(); row = conn.execute("SELECT * FROM cameras WHERE id=?", (cam_id,)).fetchone(); conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy camera.")
    return dict(row)


@app.post("/camera/{cam_id}/check")
def check_camera_now(cam_id: int, payload: CleanIn):
    """Phân tích camera NGAY (không đợi vòng lặp). Chỉ manager."""
    if payload.reporter_role != "manager":
        raise HTTPException(status_code=403, detail="Chỉ cán bộ quản lý mới được kích hoạt phân tích.")
    conn = get_db(); row = conn.execute("SELECT * FROM cameras WHERE id=?", (cam_id,)).fetchone(); conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy camera.")
    analyze_camera(dict(row))
    return get_camera(cam_id)


@app.delete("/camera/{cam_id}")
def delete_camera(cam_id: int, reporter_role: str = Query("citizen")):
    if reporter_role != "manager":
        raise HTTPException(status_code=403, detail="Chỉ cán bộ quản lý mới được xoá camera.")
    conn = get_db(); conn.execute("DELETE FROM cameras WHERE id=?", (cam_id,)); conn.commit(); conn.close()
    return {"id": cam_id, "deleted": True}


@app.get("/stats")
def stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) c FROM reports").fetchone()["c"]
    blocked = conn.execute("SELECT COUNT(*) c FROM reports WHERE clog_level='blocked'").fetchone()["c"]
    partial = conn.execute("SELECT COUNT(*) c FROM reports WHERE clog_level='partial'").fetchone()["c"]
    pending = conn.execute("SELECT COUNT(*) c FROM reports WHERE status='pending'").fetchone()["c"]
    n_cam = conn.execute("SELECT COUNT(*) c FROM cameras WHERE active=1").fetchone()["c"]
    cam_high = conn.execute("SELECT COUNT(*) c FROM cameras WHERE active=1 AND last_flood_risk='high'").fetchone()["c"]
    conn.close()
    return {
        "total_reports": total, "high_risk_drains": blocked, "partial_drains": partial,
        "pending": pending, "cameras": n_cam, "cameras_flood_high": cam_high,
        "mock_mode": detector.mock if detector else True,
    }


@app.get("/health")
def health():
    return {"ok": True, "mock_mode": detector.mock if detector else True}


# ---------------------------------------------------------------------------
# 8. PHỤC VỤ ẢNH + FRONTEND
# ---------------------------------------------------------------------------
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

if FRONTEND_DIR.exists():
    @app.get("/")
    def root():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
