---
title: EcoDrain Map
emoji: 🌊
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: mit
---

# 🌊 EcoDrain Map — Giám sát rác kênh & nguy cơ cống ngập

Web giám sát rác kênh rạch & cống ngập đô thị. **Toàn bộ AI (YOLO26s) chạy ngay trong trình duyệt** bằng `onnxruntime-web` — không cần server, miễn phí 100%.

## 2 chức năng (gộp trong 1 bản đồ)
- **📹 Giám sát camera:** camera đặt gần cống/kênh tự phân tích liên tục (ảnh kênh thật) → tính rác + mức tắc + nguy cơ ngập → chấm màu lên bản đồ (🔴 nguy cơ cao).
- **📷 Báo cáo bằng ảnh:** người dân chụp ảnh + GPS → AI phân tích → thêm điểm lên bản đồ.

Bản đồ nền OpenStreetMap. Chọn vai trò *Người dân* / *Cán bộ* ở góc phải.

> Bản web tĩnh này lưu dữ liệu trong bộ nhớ trang (tải lại là làm mới). Model AI được train từ 5 dataset công khai (~11.7k ảnh), mAP50 ≈ 0.60.
