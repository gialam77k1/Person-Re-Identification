FROM python:3.11.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements-trace.txt /app/requirements-trace.txt
RUN pip install --no-cache-dir -r /app/requirements-trace.txt
COPY src /app/src

EXPOSE 8091
CMD ["uvicorn", "src.trace_api.main:app", "--host", "0.0.0.0", "--port", "8091"]
