# Content moderation API (Phase 4). CPU only: Docker on Windows cannot pass an AMD GPU to containers.
# Base image pinned by digest (python:3.12.16-slim-trixie, checked on Docker Hub 2026-12-20).
ARG BASE=python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

FROM ${BASE} AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements-api.txt /tmp/
RUN /opt/venv/bin/pip install -r /tmp/requirements-api.txt

FROM ${BASE}
LABEL org.opencontainers.image.title="content-moderation-api" \
      org.opencontainers.image.description="Labels posts toxic / harassment / spam / ok; fine-tuned classifier with optional LLM escalation"
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MOD_DEVICE=cpu
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=deps /opt/venv /opt/venv
WORKDIR /app
COPY --chown=root:root eval/__init__.py eval/__init__.py
COPY --chown=root:root mod/ mod/
COPY --chown=root:root api/ api/
COPY --chown=root:root docs/POLICY.md docs/POLICY.md
COPY --chown=root:root prompts/ prompts/
COPY --chown=root:root models/clf_deberta-v3-small/ models/clf_deberta-v3-small/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
