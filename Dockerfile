FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libgomp1 libglib2.0-0 libusb-1.0-0 libidn2-0 libx11-6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python run.py --check && python -c "import open3d, fcl, trimesh"
EXPOSE 8000
ENV HANGAR_RUNS_DIR=/data/runs
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=4)"
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
