# Sandbox image used by the agent to execute untrusted commands.
# The agent itself runs on the host; only tool commands are run here.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ripgrep && \
    rm -rf /var/lib/apt/lists/*

# Non-root user for extra isolation
RUN useradd -m sandbox
USER sandbox
WORKDIR /workspace
