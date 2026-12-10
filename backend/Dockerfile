# ---------------------------------------------------------------------------
# Backend image: Flask API + the two XGBoost models, served by gunicorn.
# Build context = the PROJECT ROOT (not ./backend), because the API also reads
# docs/feature_schema.json. docker-compose.yml sets this up for you.
# Manual build (run from the project root):
#     docker build -f backend/Dockerfile -t loan-default-backend .
# ---------------------------------------------------------------------------

# Small official Python image (Debian "slim" = fewer extra packages)
FROM python:3.12-slim

# Don't write .pyc files; print logs immediately (no buffering)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# XGBoost needs the OpenMP runtime (libgomp1), which "slim" does not include
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Same layout as the repo: /srv/backend (code) and /srv/docs (form schema)
WORKDIR /srv/backend

# Copy requirements FIRST so Docker can cache the slow pip-install layer:
# it only re-runs when requirements.txt changes, not on every code edit.
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Now copy only what the API needs at runtime
COPY backend/app.py backend/preprocess.py ./
COPY backend/models/*.json ./models/
COPY docs/feature_schema.json /srv/docs/feature_schema.json

# Run as a normal user, not root (security best practice)
RUN useradd --create-home appuser
USER appuser

# Documents the port the API listens on inside the container
EXPOSE 5000

# gunicorn = production WSGI server (Flask's built-in server is for development only).
# 0.0.0.0 = listen on all interfaces, so traffic from outside the container can reach it.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "60", "app:app"]
