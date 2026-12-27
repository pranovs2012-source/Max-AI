"""Max AI — Flask chat app powered by Qwen 2.5 via Ollama, with a voice and a Postgres database."""
import os
import secrets
import time

from flask import Flask, Response, jsonify, redirect, render_template, request, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import database
import voice
from llm_backends import get_backend

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(HERE, "Templates" if os.path.isdir(os.path.join(HERE, "Templates")) else "templates")
HISTORY_TURNS = 10  # how many recent messages are sent to the model as context

app = Flask(__name__, template_folder=TEMPLATE_DIR)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

_db_error, _db_checked = None, 0.0


def _init_database():
    global _db_error, _db_checked
    _db_checked = time.time()
    try:
        database.init()
        _db_error = None
    except Exception as e:
        _db_error = f"Database is not reachable: {e}"


_init_database()


@app.route("/")
def index():
    return render_template("MAX_AI.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_input = ((request.json or {}).get("message") or "").strip()
    if not user_input:
        return jsonify({"error": "Empty message"}), 400

    backend, error = get_backend()
    if backend is None:
        return jsonify({"reply": f"⚠️ {error}"}), 503

    history = [(m["role"], m["content"]) for m in database.load_messages(HISTORY_TURNS)]
    history.append(("user", user_input))
    try:
        result = backend.answer(history)
    except Exception as e:
        return jsonify({"reply": f"⚠️ The model failed to answer: {e}"}), 500
    database.save_message("user", user_input)
    database.save_message("assistant", result["reply"])
    return jsonify(dict(result, model=backend.name))


@app.route("/proxy", methods=["POST"])
def proxy():
    """Forward agentic-mode chat to the server-side Ollama backend.
    Avoids the browser hitting Ollama directly (mixed-content / CORS block)."""
    import json, urllib.request, urllib.error
    body = request.get_json(silent=True) or {}
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "messages required"}), 400

    ollama_url = os.environ.get("MAX_AI_OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.environ.get("MAX_AI_OLLAMA_MODEL", "qwen2.5:3b")
    payload = json.dumps({"model": model, "messages": messages, "stream": False}).encode()
    req = urllib.request.Request(
        f"{ollama_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        return jsonify({"error": f"Ollama unreachable: {e.reason}"}), 502
    reply = (data.get("message") or {}).get("content", "").strip()
    return jsonify({"message": {"content": reply}})


@app.route("/tts", methods=["POST"])
def tts():
    """Max's voice (ElevenLabs). 404 tells the page to use the browser's own speech instead."""
    if not voice.enabled():
        return jsonify({"error": "ElevenLabs voice is not configured"}), 404
    text = ((request.json or {}).get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text"}), 400
    try:
        audio = voice.synthesize(text)
    except voice.VoiceError as e:
        return jsonify({"error": str(e)}), 502
    return Response(audio, mimetype="audio/mpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.route("/restore_history")
def restore_history():
    return jsonify({"history": database.load_messages()})


@app.route("/clear_history", methods=["POST"])
def clear_history():
    database.clear_messages()
    return jsonify({"ok": True})


@app.route("/model_info")
def model_info():
    backend, error = get_backend()
    return jsonify({"ready": backend is not None, "model": backend.name if backend else None, "error": error,
                    "voice": "elevenlabs" if voice.enabled() else "browser", "database": database.KIND,
                    "database_error": _db_error})


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", "5000")))
