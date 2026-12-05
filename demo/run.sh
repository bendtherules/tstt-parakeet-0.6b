#!/bin/sh
# Live transcription demo: builds libtstt, starts the localhost server, opens the browser.
#
#   demo/run.sh                 # http://127.0.0.1:8765/
#   PORT=9000 demo/run.sh       # another port
#   NO_BROWSER=1 demo/run.sh    # do not open a browser
#   demo/run.sh --interval-ms 300 --silence-ms 800   # extra flags go to demo/server.py
#   demo/run.sh --web           # local engine for the web app (https://spelabs-ai.github.io/tstt/, "Local app"):
#                               # builds and runs the native `build/tstt serve` (no Python needed); extra flags
#                               # (--allow-origin URL, --threads N, ...) go to it. Does not open the demo page.
#                               # (The Python server still does this too: .venv/bin/python demo/server.py --web)
#
# Listens on 127.0.0.1 only. Ctrl-C stops it.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
port=${PORT:-8765}
py="$here/.venv/bin/python"
if [ "${1:-}" = "--web" ]; then
    shift
    make -C "$here" build/tstt >/dev/null
    ls "$here"/models/*.tstt >/dev/null 2>&1 || { echo "no models/*.tstt: see README.md, Quick start" >&2; exit 1; }
    exec "$here/build/tstt" serve --port "$port" --models-dir "$here/models" "$@"
fi

make -C "$here" shared >/dev/null
if [ ! -x "$py" ]; then
    echo "creating $here/.venv (uv)"; uv venv -q -p 3.13 "$here/.venv"
fi
if ! "$py" -c "import numpy, websockets" 2>/dev/null; then
    echo "installing numpy + websockets into .venv (uv)"
    uv pip install -q -p "$py" numpy websockets
fi
ls "$here"/models/*.tstt >/dev/null 2>&1 || { echo "no models/*.tstt: see README.md, Quick start" >&2; exit 1; }

if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port is already in use (an old demo still running?). Stop it, or run: PORT=8766 demo/run.sh" >&2
    exit 1
fi

"$py" "$here/demo/server.py" --port "$port" "$@" &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true; exit 0' INT TERM
trap 'kill $pid 2>/dev/null || true' EXIT

i=0
until curl -fs "http://127.0.0.1:$port/" >/dev/null 2>&1; do
    i=$((i + 1))
    if ! kill -0 $pid 2>/dev/null || [ $i -gt 100 ]; then echo "server failed to start" >&2; exit 1; fi
    sleep 0.1
done
url="http://127.0.0.1:$port/"
if [ -z "${NO_BROWSER:-}" ]; then
    if command -v open >/dev/null 2>&1; then open "$url"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$url"; fi
fi
echo "Open $url (Chrome, Firefox or Safari). Ctrl-C to stop."
wait $pid
