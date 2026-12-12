# Container for batch data tooling (import, landmark extraction, audit, checks).
# Data and caches are mounted at /data; nothing personal is baked into the image.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN uv build --wheel --out-dir /dist

FROM python:3.12-slim
RUN apt-get update -q && apt-get install -y -q --no-install-recommends libegl1 libgles2 libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 finsl
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir "$(ls /tmp/*.whl)[landmarks,compat]" && rm /tmp/*.whl
USER finsl
ENV XDG_CACHE_HOME=/home/finsl/.cache
RUN finsl landmarks fetch-model
WORKDIR /data
VOLUME ["/data"]
ENTRYPOINT ["finsl"]
CMD ["--help"]
