#!/bin/zsh
cd -- "${0:A:h}" || exit 1
url="http://127.0.0.1:8765"

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "Vacua needs Python 3.10 or later to start."
    exit 1
fi

vacua_ready() {
    /usr/bin/curl --noproxy '*' --silent --fail --max-time 2 "$url/api/state" |
        python3 -c 'import json, sys; data = json.load(sys.stdin); sys.exit(not any(r["id"] == "reference-mirror-quintic" for r in data["runs"]))' 2>/dev/null
}

if vacua_ready; then
    /usr/bin/open "$url"
    exit $?
fi

(
    for attempt in {1..20}; do
        sleep 0.5
        if vacua_ready; then
            /usr/bin/open "$url"
            break
        fi
    done
) &
echo "Keep this window open while using Vacua. Press Control-C here to stop it."
exec python3 -B server.py --port 8765
