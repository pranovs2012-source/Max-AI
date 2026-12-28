"""Mad Max — Windows launcher.

Starts Ollama (if not already running), waits for it to load qwen2.5:3b,
then starts the Flask server and opens the browser automatically.
"""
import os
import subprocess
import sys
import threading
import time
import webbrowser

# ── Paths ────────────────────────────────────────────────────────────────────
if getattr(sys, "frozen", False):
    # Running as a PyInstaller bundle
    BASE_DIR = sys._MEIPASS  # noqa: SLF001
    APP_DIR  = BASE_DIR
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    APP_DIR  = BASE_DIR

os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)

PORT = int(os.environ.get("PORT", "5000"))
OLLAMA_MODEL = os.environ.get("MAX_AI_OLLAMA_MODEL", "qwen2.5:3b")

# ── Helpers ──────────────────────────────────────────────────────────────────
def log(msg):
    print(f"[Mad Max] {msg}", flush=True)


def ollama_running():
    """Return True if Ollama is already listening."""
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def start_ollama():
    """Launch ollama serve in the background if it isn't already up."""
    if ollama_running():
        log("Ollama is already running.")
        return
    log("Starting Ollama…")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    # Wait up to 15 s for Ollama to become ready
    for _ in range(30):
        time.sleep(0.5)
        if ollama_running():
            log("Ollama is ready.")
            return
    log("Warning: Ollama did not respond in time — continuing anyway.")


def ensure_model():
    """Pull the model if it isn't already downloaded."""
    import json, urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as r:
            data = json.loads(r.read())
        names = [m["name"] for m in data.get("models", [])]
        if OLLAMA_MODEL in names:
            log(f"Model {OLLAMA_MODEL} is ready.")
            return
    except Exception:
        pass
    log(f"Pulling {OLLAMA_MODEL} — this may take a few minutes on first run…")
    subprocess.run(["ollama", "pull", OLLAMA_MODEL], check=False)


def open_browser():
    time.sleep(2)
    webbrowser.open(f"http://localhost:{PORT}")


def start_flask():
    from waitress import serve as waitress_serve
    from MAX_AI import app
    log(f"Flask is running at http://localhost:{PORT}")
    waitress_serve(app, host="127.0.0.1", port=PORT)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    start_ollama()
    ensure_model()
    threading.Thread(target=open_browser, daemon=True).start()
    start_flask()
