# Build from the repository root: docker build -f deploy/Dockerfile -t photoagent .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf \
    TORCH_HOME=/cache/torch \
    PHOTOAGENT_HOME=/cache/photoagent

WORKDIR /workspace
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE THIRD_PARTY_NOTICES.md multimodal_config.yaml ./
COPY photoagent/ photoagent/
COPY benchmarks/ benchmarks/
COPY config/ config/
# Pass --build-arg EXTRAS=paper for the local stack on a GPU-enabled Docker host.
ARG EXTRAS
RUN if [ -n "$EXTRAS" ]; then \
        apt-get update && apt-get install -y --no-install-recommends git build-essential \
        && rm -rf /var/lib/apt/lists/* \
        && python -m pip install -e ".[$EXTRAS]"; \
    else python -m pip install -e .; fi

VOLUME ["/cache"]
ENTRYPOINT ["photoagent"]
CMD ["--help"]
