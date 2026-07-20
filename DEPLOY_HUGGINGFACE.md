# 🚀 Đưa EcoDrain Map lên mạng PUBLIC (Hugging Face Spaces) — MIỄN PHÍ

Sau các bước này, web sẽ có 1 đường link dạng
`https://<tên-bạn>-ecodrain-map.hf.space` mà **ai cũng vào được** (không chỉ máy bạn),
chạy **HTTPS** nên **GPS trên điện thoại hoạt động**.

---

## Bước 1 — Tạo tài khoản
1. Vào https://huggingface.co → **Sign Up** (miễn phí).

## Bước 2 — Tạo Space
1. Bấm avatar → **New Space** (hoặc vào https://huggingface.co/new-space).
2. Điền:
   - **Space name:** `ecodrain-map`
   - **License:** tuỳ chọn (ví dụ `mit`)
   - **Select the SDK:** chọn **Docker** → **Blank**
   - **Hardware:** để mặc định **CPU basic (free)**
   - **Public**
3. Bấm **Create Space**.

## Bước 3 — Đưa code lên (chọn 1 trong 2 cách)

### Cách A — Kéo thả trên web (dễ nhất, không cần biết git)
1. Trong Space vừa tạo, mở tab **Files** → **Add file** → **Upload files**.
2. Kéo thả **toàn bộ nội dung thư mục `ecodrain-map/`** vào:
   `Dockerfile`, `requirements-hf.txt`, `README.md`, `.dockerignore`,
   và các thư mục `backend/`, `frontend/`, `data/`.
   > ⚠️ Giữ nguyên cấu trúc thư mục (backend/main.py phải nằm trong thư mục backend).
3. Bấm **Commit changes to main**.

### Cách B — Dùng git (nếu quen dòng lệnh)
```bash
cd ecodrain-map
git init
git remote add origin https://huggingface.co/spaces/<username>/ecodrain-map
git add .
git commit -m "EcoDrain Map"
git push origin main
# Khi hỏi mật khẩu: dán Access Token (Settings → Access Tokens → New token, quyền write)
```

## Bước 4 — Chờ build
- Space sẽ tự **Building** (vài phút). Xong sẽ chuyển **Running**.
- Mở tab **App** → thấy trang báo cáo. Link công khai:
  - Trang báo cáo: `https://<username>-ecodrain-map.hf.space/`
  - Bản đồ: `https://<username>-ecodrain-map.hf.space/map.html`
  - Bản đồ cho cán bộ: `.../map.html?role=manager`

→ Gửi link này cho ai cũng vào xem/dùng được. 🎉

---

## 🤖 Gắn model AI thật (sau khi train xong)

Web ở trên chạy **chế độ mock** (kết quả mô phỏng). Khi có `best.onnx` từ Colab:

1. Sửa `requirements-hf.txt`, thêm dòng:
   ```
   onnxruntime==1.19.2
   ```
   > (Không cần `ultralytics`/`torch` nặng nếu chạy suy luận thuần ONNX — xem ghi chú README.)
2. Upload file `best.onnx` vào thư mục `backend/model/` của Space.
3. Space tự build lại → tự chuyển sang dùng model thật (tắt mock).

Đổi V1 → V2: chỉ **thay file** `backend/model/best.onnx` rồi để Space build lại. Không sửa web.

---

## ⚠️ Lưu ý quan trọng về lưu trữ (free tier)

- Ổ đĩa của Space free là **tạm thời**: mỗi lần Space **build lại / khởi động lại**, file
  `reports.db` và ảnh trong `uploads/` sẽ **bị xoá về trống**.
- Với **demo cuộc thi** thì thường chấp nhận được (nhập lại vài điểm là có dữ liệu).
- Muốn lưu **vĩnh viễn**: HF có "Persistent Storage" nhưng **tính phí**; hoặc chuyển DB sang
  dịch vụ free bên ngoài (ví dụ Supabase/Postgres free). Không bắt buộc cho demo.

## 💤 Space ngủ khi không dùng
- Space free sẽ "ngủ" sau một thời gian không ai truy cập, và **tự thức dậy** khi có người mở link
  (lần đầu chờ ~30 giây). Hoàn toàn miễn phí.
