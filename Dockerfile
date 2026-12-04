FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    TF_NUM_INTRAOP_THREADS=2 \
    TF_NUM_INTEROP_THREADS=1
WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps -e .

COPY .streamlit ./.streamlit
COPY streamlit_app.py ./
COPY artifacts/session_20261125 ./artifacts/session_20261125
COPY artifacts/session_20261204 ./artifacts/session_20261204
COPY data/rbi_fbil_f14bbb0.csv ./data/rbi_fbil_f14bbb0.csv

RUN mkdir /state && chown 10001:10001 /state
USER 10001:10001
