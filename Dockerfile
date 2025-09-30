# -----------------------------
# 1. Base image with PyTorch + CUDA + cuDNN
# -----------------------------
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

# -----------------------------
# 2. System dependencies
# -----------------------------
RUN apt-get update && apt-get install -y \
    git wget curl unzip ffmpeg libsm6 libxext6 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------
# 3. Set working directory
# -----------------------------
WORKDIR /app

# -----------------------------
# 4. Copy requirements first (for Docker caching)
# -----------------------------
COPY requirements.txt .

RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# -----------------------------
# 5. Copy project code
# -----------------------------
COPY . .

# -----------------------------
# 6. Expose Gradio port
# -----------------------------
EXPOSE 7860

# -----------------------------
# 7. Default run command
# -----------------------------
CMD ["python", "app.py"]
