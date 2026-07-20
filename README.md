---
title: EcoDrain Map
emoji: 🌊
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🌊 EcoDrain Map — Bản đồ giám sát rác kênh & nguy cơ tắc cống đô thị

Hệ thống AI phát hiện **rác nổi + miệng cống** qua ảnh, gắn **tọa độ GPS**, tính **% rác che miệng cống** để phân **3 mức tắc** (🟢 không tắc / 🟡 tắc nhẹ / 🔴 tắc nặng) và **nguy cơ ngập**, rồi hiển thị lên **bản đồ trực tuyến** (heatmap rác + marker cống/camera) để người dân báo cáo và cán bộ điều phối dọn dẹp.

> Dự án cuộc thi AI bảo vệ môi trường (học sinh THPT). Code có comment tiếng Việt, tham số quan trọng nằm trong `data/config.json`.

## ✨ 2 CHỨC NĂNG CHÍNH

1. **📹 Giám sát camera (tự động, liên tục):** đăng ký camera đặt gần cống/kênh (loại *demo* mô phỏng, hoặc *snapshot* lấy ảnh từ URL camera công khai). Backend chạy vòng lặp nền, cứ vài giây tự phân tích 1 khung hình → tính rác + mức tắc cống + **nguy cơ ngập** → tự "chấm" trạng thái lên bản đồ (🔴 = nguy cơ cao) để đội đi dọn. Không chỉ chụp 1 lần rồi thôi.
2. **📷 Chụp ảnh để báo cáo (người dân chủ động):** người dân/học sinh chụp ảnh + lấy GPS → AI phân tích → gửi điểm báo cáo lên bản đồ.

---

## 🧩 Kiến trúc

```
Người dùng (điện thoại) → chụp ảnh + GPS → Backend FastAPI → YOLO26n
     → tính % che cống → phân 3 mức → lưu SQLite → Bản đồ Leaflet
```

- **3 class AI:** `floating_trash` (0), `drain` (1), `trash_pile` (2)
- **3 mức tắc** theo % rác che miệng cống: `< 20%` clear · `20–60%` partial · `> 60%` blocked (ngưỡng trong `config.json`)

---

## ⚡ Chạy nhanh (chế độ MOCK — chưa cần model)

Backend chạy được **ngay cả khi chưa có model** để dựng và test web trước.

```bash
# 1) Cài thư viện (chế độ mock chỉ cần fastapi, uvicorn, pillow, numpy...)
pip install -r requirements.txt

# 2) Chạy backend TỪ THƯ MỤC GỐC dự án (ecodrain-map/)
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Mở trình duyệt:

- **Trang báo cáo:** http://localhost:8000/  (hoặc `/report.html`)
- **Trang bản đồ:** http://localhost:8000/map.html
- Trang bản đồ cho **cán bộ**: http://localhost:8000/map.html?role=manager

> Ở chế độ mock, AI trả kết quả **mô phỏng** (số rác + mức tắc ngẫu nhiên hợp lý) để bạn test đủ luồng: chụp → GPS → gửi → thấy kết quả → điểm hiện lên bản đồ.

---

## 📁 Cấu trúc thư mục

```
ecodrain-map/
├── data/
│   ├── merge_datasets.py     # gộp + remap 3 class + tự tính mức tắc + chia train/val/test
│   ├── config.json           # ngưỡng confidence, ngưỡng % che phủ 3 mức, đường dẫn model
│   └── dataset.yaml          # tự sinh lại bởi merge_datasets.py
├── training/
│   └── train_yolo26n.ipynb   # train trên Colab GPU T4, xuất best.pt + best.onnx + biểu đồ
├── backend/
│   ├── main.py               # FastAPI API + mock + tính % che phủ + SQLite
│   ├── model/                # đặt best.onnx ở đây để tắt mock
│   ├── uploads/              # ảnh báo cáo đã lưu
│   └── reports.db            # tự tạo khi chạy
├── frontend/
│   ├── report.html           # trang chụp & báo cáo (mobile-first)
│   ├── map.html              # bản đồ dashboard (heatmap + marker cống)
│   ├── style.css
│   └── app.js
├── requirements.txt
└── README.md
```

---

## ✅ Model V1 — ĐÃ TRAIN SẴN (kèm trong repo)

Model **YOLO26s** đã được train thật trên GPU và đặt sẵn tại `backend/model/best.onnx` → backend **tự dùng model thật** (tắt mock) khi khởi động.

**Dữ liệu:** 11.752 ảnh gộp từ 5 dataset Roboflow (remap 3 class): `floating_trash` 7.180 ảnh · `trash_pile` 3.572 ảnh · `drain` 1.000 ảnh.

**Kết quả trên tập test:**

| Class | mAP50 |
|---|---|
| floating_trash (rác nổi) | 0.852 |
| drain (miệng cống) | 0.603 |
| trash_pile (đống rác) | 0.335 |
| **Tổng (mAP50)** | **0.597** (vượt mục tiêu ≥ 0.55) |

Biểu đồ đánh giá (đưa vào báo cáo): `training/runs/ecodrain_v1/` → `confusion_matrix.png`, `BoxPR_curve.png`, `results.png`.

**Train lại / ra V2** (khi có thêm ảnh team chụp) — chạy trên máy có GPU:
```bash
pip install ultralytics roboflow
ROBOFLOW_API_KEY=xxxx python data/download_datasets.py   # tải dataset công khai
python data/build_training_set.py                        # gộp + remap 3 class + dataset.yaml
python training/train_local.py                           # train GPU + tự copy best.onnx vào backend
```
Ra V2 chỉ cần **thay file `backend/model/best.onnx`** rồi restart backend — không sửa web.

---

## 🗃️ (Tuỳ chọn) Chuẩn bị dữ liệu & train chi tiết

### Bước 1 — Gộp dataset (Nguồn A + B)

1. Tải các dataset công khai qua Roboflow (export **YOLOv8/YOLO format**), giải nén vào `data/raw/...`.
   Gợi ý nguồn: YOLO Waste Detection, TACO, Waste in Water, FloW (rác); Storm drain model, Manhole/drain inlet (cống).
2. Mở `data/merge_datasets.py`, khai báo biến `SOURCES`: mỗi nguồn trỏ tới thư mục + **bảng remap** class-id-gốc → class chuẩn (0/1/2).
3. Chạy:
   ```bash
   python data/merge_datasets.py
   ```
   Script sẽ: remap về 3 class → **tự tính % che cống & gán 3 mức tắc** → chia **70/20/10** → sinh `data/dataset.yaml` → in **thống kê class + phân bố 3 mức** và **cảnh báo** class/mức nào < 100 mẫu (đặc biệt `drain` và `blocked`).

### Bước 2 — Train trên Colab (V1)

- Mở `training/train_yolo26n.ipynb` trên Google Colab, bật **GPU T4**.
- Nén `data/merged` thành `merged.zip`, upload, chạy hết notebook.
- Kết quả: `best.pt`, `best.onnx`, confusion matrix, PR curve, mAP per-class. Mục tiêu **mAP50 ≥ 0.55**.

### Bước 3 — Gắn model vào backend

```bash
# đặt file vừa train vào backend/model/
cp best.onnx backend/model/best.onnx
# restart backend → tự tắt mock, chạy model thật
```

`config.json` đã trỏ `model_path` = `backend/model/best.onnx`. Nếu có file, backend tự dùng model thật; nếu không, tự về mock.

---

## 🔄 Đổi model V1 → V2 (KHÔNG sửa web/backend)

Khi team đã chụp + label thêm ảnh cống VN (Nguồn B), train lại ra V2:

1. Train lại theo notebook (dataset = Nguồn A + B).
2. **Thay file** `backend/model/best.onnx` bằng bản V2 (giữ nguyên tên, hoặc đổi `model_path` trong `config.json`).
3. **Restart backend** → xong.

Danh sách 3 class giữ nguyên giữa V1 và V2 nên web/backend không cần đổi dòng code nào.

---

## 📱 Test GPS trên điện thoại thật (cần HTTPS)

`navigator.geolocation` **chỉ hoạt động trên HTTPS** (hoặc `localhost`). Để chụp trên điện thoại thật, tạo tunnel HTTPS tới backend:

```bash
# ví dụ dùng ngrok
ngrok http 8000
```

- Mở link `https://xxxx.ngrok-free.app/` trên điện thoại → cấp quyền vị trí → chụp → gửi.
- Nếu người dùng **từ chối GPS**: trang tự cho **ghim tay** trên bản đồ nhỏ (fallback), và thử đọc **GPS trong EXIF ảnh** (phụ trợ).

---

## 👥 Phân quyền (demo)

| Vai trò | Quyền |
|---|---|
| `citizen` | Gửi báo cáo + xem bản đồ |
| `manager` | Thêm: đánh dấu **"đã dọn"**, xem **bảng điều phối** + **thống kê** |

Chọn vai trò ở màn hình đầu trang báo cáo, hoặc qua URL `?role=manager`. **Đây là demo** — triển khai thật cần đăng nhập & xác thực.

---

## 🔌 API tóm tắt

| Method | Endpoint | Chức năng |
|---|---|---|
| POST | `/report` | Nhận ảnh(base64)+GPS+role → AI → % che + 3 mức → lưu DB → trả JSON + ảnh có box |
| GET | `/reports` | Danh sách điểm (lọc `status`, `clog_level`, `since`) |
| GET | `/heatmap` | Tọa độ + trọng số (mật độ rác) cho heatmap |
| PATCH | `/report/{id}/clean` | Đánh dấu đã dọn (**chỉ manager**) |
| GET | `/stats` | Tổng điểm, số cống tắc nặng, số chưa dọn |
| GET | `/health` | Kiểm tra backend + có đang mock không |

---

## 🎬 Kịch bản demo toàn luồng

1. Chạy backend (mock hoặc model thật).
2. Mở `report.html` (điện thoại qua ngrok) → chọn vai trò → chụp ảnh → lấy GPS → **Gửi**.
3. Xem kết quả: ảnh có bounding box + số rác + mức tắc cống.
4. Mở `map.html?role=manager` → thấy **heatmap rác** + **marker cống** màu theo mức tắc.
5. Click marker cống tắc nặng → **"Đánh dấu đã dọn"** → marker cập nhật trạng thái.

---

## ⚠️ Hạn chế (nên đưa vào báo cáo — điểm cộng khoa học)

- GPS trình duyệt cần HTTPS + quyền người dùng; sai số vài mét.
- Mức tắc suy từ % rác che **nhìn từ ảnh**, không đo dòng chảy thật; rác trong lòng cống (khuất) có thể bị bỏ sót.
- Nhãn 3 mức tự động (Nguồn A) dựa trên chồng lấp bounding box → có sai số, cần **rà tay một phần** trước khi train.
- Lá khô/rác dễ bị nhận nhầm thành cống (false positive) — thách thức đã ghi nhận trong các nghiên cứu storm drain.
- Phân vai trò đơn giản; triển khai thật cần đăng nhập.

## 📚 Cơ sở khoa học (trích dẫn)

- Iqbal et al. — *Automating Visual Blockage Classification of Culverts with Deep Learning* (bộ ICOB).
- Giải pháp AIoT của NVIDIA: pipeline 2 tầng (YOLO phát hiện cống → phân 3 mức clear/partial/blocked), ~88% accuracy.
- **YOLO-SDD** (2024): YOLOv5 cải tiến phát hiện cống mặt đường nhiều trạng thái, mAP 89.6% (dataset SDUC, USA).
- Boller et al. (2019): định vị hạ tầng thoát nước từ ảnh mặt đường.
- Rác nổi: **FloW** (ICCV 2021) và các bộ Roboflow.
