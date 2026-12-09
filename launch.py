"""Start or reopen this lab's local dashboard without duplicate processes."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8501"


def healthy():
    try:
        with urllib.request.urlopen(URL + "/_stcore/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    os.chdir(ROOT)
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    pidfile = log_dir / "dashboard.json"
    if healthy():
        if not pidfile.exists():
            raise SystemExit("Port 8501 is in use. Start the dashboard with: python -m streamlit run app.py --server.port 8502")
    else:
        with (log_dir / "dashboard.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        pidfile.write_text(json.dumps({"pid": process.pid, "url": URL, "root": str(ROOT)}))
        for _ in range(90):
            if healthy():
                break
            if process.poll() is not None:
                raise SystemExit("Dashboard stopped. Check logs/dashboard.log.")
            time.sleep(0.5)
        else:
            raise SystemExit("Dashboard is still starting. Check logs/dashboard.log.")
    print(f"BCI Focus Lab is ready: {URL}")
    if "--no-browser" not in sys.argv:
        subprocess.run(["open", URL], check=False)


if __name__ == "__main__":
    main()
