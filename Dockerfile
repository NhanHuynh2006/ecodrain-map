# Dockerfile deploy EcoDrain Map lên Hugging Face Spaces (SDK: docker) - CHẠY MODEL AI THẬT
# HF Spaces chạy container bằng user id 1000, cổng 7860.

FROM python:3.10-slim

# Thư viện hệ thống cho Pillow/OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# User không phải root để có quyền ghi DB + uploads
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /app

# Cài PyTorch bản CPU trước (nhẹ hơn nhiều bản CUDA) để ultralytics không kéo bản nặng
RUN pip install --no-cache-dir --user \
    torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

# Cài phần còn lại (fastapi, ultralytics, onnxruntime...)
COPY --chown=user requirements-hf.txt .
RUN pip install --no-cache-dir --user -r requirements-hf.txt

# Copy mã nguồn + model + ảnh demo thật
COPY --chown=user . .

EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
