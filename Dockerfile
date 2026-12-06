FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3

ARG REVISION=local
LABEL org.opencontainers.image.source="https://github.com/arrathikan/WattOptima" \
      org.opencontainers.image.revision="$REVISION"

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    WATTOPTIMA_CATBOOST_MODEL=/models/runtime_catboost.pkl

WORKDIR /app
RUN pip install --no-cache-dir uv==0.9.2 \
    && groupadd --gid 10001 wattoptima \
    && useradd --uid 10001 --gid 10001 --create-home wattoptima

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra ui --no-install-project

COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra ui --no-editable
COPY runtime_app.py ./
COPY .streamlit/ .streamlit/
COPY assets/ assets/
COPY examples/ examples/

USER wattoptima
EXPOSE 8501
CMD ["streamlit", "run", "runtime_app.py", "--server.headless=true", "--server.address=0.0.0.0", "--server.port=8501"]
