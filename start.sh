#!/usr/bin/env bash
# Start the API in the background, wait until it's healthy, then run the UI in the foreground.
set -euo pipefail

uvicorn app.api:app --host 0.0.0.0 --port 8000 &
API_PID=$!

python - <<'PY'
import time, urllib.request
for _ in range(150):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        print("API is up")
        break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("API did not start within 5 minutes")
PY

kill -0 "$API_PID"
exec streamlit run ui/streamlit_app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
    --server.headless true --browser.gatherUsageStats false
