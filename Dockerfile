FROM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 COACH_DATA=/src/data COACH_FRONTEND=/src/frontend/dist
WORKDIR /src
COPY pyproject.toml ./
COPY coach ./coach
COPY data ./data
COPY --from=frontend /ui/dist /src/frontend/dist
RUN pip install --no-cache-dir ".[web]" && useradd --create-home coach && mkdir /work && chown coach:coach /work
USER coach
WORKDIR /work
RUN coach ingest --synthetic --weeks 12 --seed 7 --end 2026-03-01 --index
ENTRYPOINT ["coach"]
CMD ["plan", "--day", "2026-03-01", "--arm", "full", "--provider", "sim"]
