"""Smoke test: start the Streamlit app and check it renders.

Run:  python tests/smoke_streamlit.py
Exits 0 when /healthz returns 200 and the main page returns 200 HTML.
"""

import subprocess
import sys
import time
import urllib.request

PORT = 8503
BASE = f"http://127.0.0.1:{PORT}"

proc = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        str(PORT),
        "--server.headless",
        "true",
        "--server.address",
        "127.0.0.1",
    ],
    cwd="/home/hatch/workspace/multi-model-qa",
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

try:
    deadline = time.time() + 60
    health_ok = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=3) as resp:
                if resp.status == 200:
                    health_ok = True
                    break
        except Exception:
            time.sleep(1)
    assert health_ok, "/healthz did not return 200 within 60s"
    with urllib.request.urlopen(BASE + "/", timeout=10) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8", errors="ignore")
    assert "streamlit" in html.lower() or "<!doctype html>" in html.lower()
    print("SMOKE OK: /healthz 200, main page 200")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
