"""
Flask Web Application for Aria Voice Agent.
Serves the real-time voice and text chat interface.

Run with:
    python web_app.py
Then open:
    http://127.0.0.1:5000 in your browser.
"""
import sys
import os
from pathlib import Path
from flask import Flask, render_template, jsonify

# Configure UTF-8 encoding for Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    import socket
    # Check if ws_server is up on 8765
    is_ws_up = False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", 8765)) == 0:
            is_ws_up = True
    return jsonify({
        "status": "ok",
        "ws_server_running": is_ws_up,
        "ws_url": "ws://127.0.0.1:8765/ws/voice-agent"
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n============================================================")
    print(f" 🌐 Aria Voice & Text Web Interface is starting...")
    print(f" Open your browser: http://127.0.0.1:{port}")
    print(f" Make sure 'python ws_server.py' is running in another window.")
    print(f"============================================================\n")
    app.run(host="127.0.0.1", port=port, debug=False)
