from pathlib import Path
import json
import os
import signal
import subprocess

root = Path(__file__).resolve().parent
file = root / "logs" / "dashboard.json"
if file.exists():
    saved = json.loads(file.read_text())
    pid = int(saved["pid"])
    command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    if "streamlit run app.py" in command and str(root / ".venv") in command:
        os.kill(pid, signal.SIGTERM)
        print("BCI Focus Lab stopped. Your recordings and results are saved.")
    else:
        print("The saved dashboard process is no longer running.")
    file.unlink(missing_ok=True)
else:
    print("BCI Focus Lab is already stopped.")
