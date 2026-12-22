"""Start NoBluff with one command:   python run.py

Starts the backend, waits until it's ready, then opens the chat window in your
browser. Press Ctrl+C once in this terminal to stop everything.
"""
import subprocess
import sys
import time
import urllib.request

HEALTH = "http://127.0.0.1:8000/health"

print("Starting NoBluff's backend (the first start can take a minute or two)...")
backend = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--host", "127.0.0.1", "--port", "8000"])

try:
    for _ in range(300):                       # wait up to 10 minutes
        if backend.poll() is not None:
            sys.exit("\nThe backend stopped with an error. Copy the red text above and send it to me.")
        try:
            urllib.request.urlopen(HEALTH, timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        sys.exit("\nThe backend didn't start within 10 minutes.")

    print("\nBackend ready. Opening the chat window in your browser...\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py"])
except KeyboardInterrupt:
    pass
finally:
    backend.terminate()
    print("\nNoBluff stopped.")
