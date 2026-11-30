FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_TEMP_DIR=/tmp/gradio

WORKDIR /home/user/app

COPY --chown=user:user requirements_spaces.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements_spaces.txt

COPY --chown=user:user . .
RUN pip install --no-cache-dir --no-build-isolation --no-deps -e . \
    && bash third_party/siftflow_cpp/build.sh

USER user
EXPOSE 7860

CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860", "--mode", "fastapi"]
