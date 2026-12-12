# Reproducible container for OpenDeNovo (Journal of Cheminformatics peer review)
FROM mambaorg/micromamba:1.5.10-noble

LABEL org.opencontainers.image.title="OpenDeNovo" \
      org.opencontainers.image.description="Unified open-source SBDD, LBDD, and Hybrid de novo drug design framework" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/MoazHosnyTaha/OpenDeNovo"

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

USER $MAMBA_USER
WORKDIR /app

# Install Python 3.11 + Open Babel from conda-forge
RUN micromamba install -y -n base -c conda-forge \
    python=3.11 \
    openbabel \
    pip \
    && micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1

COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml README.md LICENSE ./
COPY --chown=$MAMBA_USER:$MAMBA_USER src ./src
COPY --chown=$MAMBA_USER:$MAMBA_USER configs ./configs
COPY --chown=$MAMBA_USER:$MAMBA_USER tests ./tests

RUN pip install --no-cache-dir -e ".[sbdd,dev]"

# Verify installation at build time
RUN opendenovo --help

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "opendenovo"]
CMD ["--help"]
