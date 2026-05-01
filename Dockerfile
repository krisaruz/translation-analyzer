# 翻译数据分析系统 - Docker镜像
# 基于Python 3.9官方镜像

FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# 复制requirements.txt
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 预下载fastText语言识别模型
RUN wget -q https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin \
    -O /app/lid.176.bin

# 复制项目文件
COPY src/ ./src/
COPY utils/ ./utils/
COPY main.py .
COPY verify_installation.py .

# 创建必要的目录
RUN mkdir -p /app/data /app/output /app/models

# 预下载BGE-M3模型（可选，减少首次运行时间）
# 注意：这会增加镜像大小约2GB
# RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# 设置数据卷
VOLUME ["/app/data", "/app/output"]

# 设置默认命令
CMD ["python", "main.py"]

# 使用说明：
# 构建镜像：docker build -t translation-analyzer .
# 运行容器：docker run -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output translation-analyzer
