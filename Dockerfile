FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.15.0 --index-url https://pytorch.org

COPY requirements.txt .
RUN grep -v "^torch==" requirements.txt > req_no_torch.txt && \
    pip install --no-cache-dir -r req_no_torch.txt && \
    rm req_no_torch.txt

COPY config.yaml app.py ./
COPY src/ ./src/
COPY data/ ./data/
COPY logs/ ./logs/
COPY artifacts/production/model_metrics.json ./artifacts/production/model_metrics.json
COPY static/ ./static/

RUN printf '#!/bin/sh\npython -m src.sagemaker_serve\n' > /usr/local/bin/serve && \
    chmod +x /usr/local/bin/serve

EXPOSE 8000 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
