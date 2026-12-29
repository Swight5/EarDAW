FROM mcr.microsoft.com/devcontainers/python:3-3.12-trixie

RUN apt-get update \
    && apt-get install -y --no-install-recommends libportaudio2 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o vscode -g vscode /opt/stemsight

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /usr/local/bin/
