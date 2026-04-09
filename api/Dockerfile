FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --upgrade pip

# 先装 CPU 版 torch，避免拉到有问题的 CUDA 相关包
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# 再装其余依赖
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]