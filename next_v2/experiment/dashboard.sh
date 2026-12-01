#!/bin/bash
# Local-only dashboard: bound to 127.0.0.1, Streamlit usage statistics disabled.
cd "$(dirname "$0")"
exec ~/.venvs/nlu-regex/bin/streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501 \
  --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none
