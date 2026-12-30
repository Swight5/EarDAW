#!/usr/bin/env bash
# Runs at every start of the codespace or container. The studio then also runs while the editor still loads, or waits for you to trust the folder.
set -euo pipefail

# Only terminals in the editor know the address of the codespace. The studio needs it, because it answers no page from any other address.
told=/workspaces/.codespaces/shared/environment-variables.json
if [ "${CODESPACES:-}" = true ] && [ -z "${CODESPACE_NAME:-}" ] && [ -f "$told" ]; then
    CODESPACE_NAME=$(uv run --no-sync python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("CODESPACE_NAME", ""))' "$told")
fi
export CODESPACE_NAME="${CODESPACE_NAME:-}"
export GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN="${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"

nohup setsid uv run --no-sync eardaw ui --port 8420 --no-open > /tmp/eardaw-studio.log 2>&1 < /dev/null &
for _ in $(seq 40); do
    (exec 3<> /dev/tcp/127.0.0.1/8420) 2> /dev/null && echo "The studio is running. Its log is /tmp/eardaw-studio.log." && exit
    sleep 0.5
done
echo "The studio did not start:" && cat /tmp/eardaw-studio.log && exit 1
