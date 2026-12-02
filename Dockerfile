# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.14

# Shared runtime base with OpenSSL and OS root CAs (required for RFC 3161 TSA verification).
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 fhand \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash fhand


# Development & test image (includes pytest, pytest-cov, pyhanko).
FROM base AS dev

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra dev --no-install-project

COPY LICENSE README.md ./
COPY src ./src
COPY tests ./tests
RUN uv sync --frozen --extra dev \
    && chown -R fhand:fhand /opt/venv /app

USER fhand
WORKDIR /app

CMD ["pytest", "--basetemp=/tmp/pytest"]


# Dependency + package builder for the lean runtime image.
FROM base AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY LICENSE README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


# Default production/CLI/workbench image (minimal, non-root, no build tools).
FROM base AS runtime

COPY --from=builder --chown=fhand:fhand /opt/venv /opt/venv

RUN mkdir -p /work/cases /work/data \
    && chown -R fhand:fhand /work

USER fhand
WORKDIR /work

ENTRYPOINT ["fhand"]
CMD ["--help"]
