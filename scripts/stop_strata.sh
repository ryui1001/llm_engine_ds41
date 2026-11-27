#!/bin/bash
set -euo pipefail

ROOT="/home/inui/デスクトップ/interests/local_llm"
STATE="$ROOT/reports/model-comparison-20261108/runtime/deepseek"

echo "Stopping Strata server..."
if [ -f "$STATE/server.pid" ]; then
    PID="$(cat "$STATE/server.pid")"
    if kill -0 "$PID" 2>/dev/null; then
        kill "$PID" || true
        echo "Killed PID $PID"
    fi
    rm -f "$STATE/server.pid"
fi

# Also kill any leftover bwrap or strata processes
pkill -f "serve.server --engine strata" || true
pkill -f "/engine/strata" || true
echo "Strata server stopped."
