# The caller of an evaluation suite, with the tools to make its network worse.
# Built and started by infra/netem/run.sh; Dockerfile.dockerignore lists the
# only files that get in here.
FROM ghcr.io/astral-sh/uv:0.13.1-python3.12-trixie-slim@sha256:e28141cccc682844c7bed0cb7e5b2b4522c1f72f1d5116c7d22710d0d421f7dc

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends iproute2 iptables iputils-ping socat \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
WORKDIR /app

# The dependencies first: they change far less often than the source.
COPY pyproject.toml uv.lock ./
COPY src/duplex/pyproject.toml src/duplex/
COPY src/clinic/pyproject.toml src/clinic/
COPY src/duplex_eval/pyproject.toml src/duplex_eval/
RUN uv sync --frozen --no-dev --package duplex_eval --no-install-workspace

COPY . .
RUN uv sync --frozen --no-dev --package duplex_eval

# A run records its commit by asking git, but the image has neither git nor the
# history. This answers with the commit that run.sh found on the host.
RUN printf '#!/bin/sh\nprintf "%%s\\n" "$NETEM_GIT_SHA"\n' > /usr/local/bin/git \
    && chmod 755 /usr/local/bin/git \
    && install -d -m 1777 .cache

# The calls run as the person who started them, who has no home in here.
ENV PATH="/app/.venv/bin:$PATH" HOME=/tmp
ENTRYPOINT ["python", "infra/netem/netem.py"]
