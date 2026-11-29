ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
USER root
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && (id -u ionoscope >/dev/null 2>&1 || useradd --uid 10001 --create-home ionoscope)
COPY app ./app
USER 10001
EXPOSE 8003
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
