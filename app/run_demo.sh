#!/usr/bin/env bash
# Start the web app on 0.0.0.0:5000 (used in GitHub Codespaces; see the README).
# Needs the server packages and the models in app/models (.devcontainer/post-create.sh does both).
set -euo pipefail
cd "$(dirname "$0")"
export ORT_DISABLE_TELEMETRY=1
# Same server as app/Dockerfile: one worker (one copy of the models), threads for the page.
exec gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 --timeout 120 "app:create_app()"
