"""Language-model backends for Max AI.

Choose one with the MAX_AI_BACKEND environment variable:

  ollama (default)  Any model served by a local Ollama instance (default model: qwen2.5:3b).
                    Set MAX_AI_OLLAMA_MODEL to use a different model tag.
                    Set MAX_AI_OLLAMA_URL to override the base URL (default: http://localhost:11434).
  gguf              Any open-weight model in GGUF format running locally through llama.cpp.
                    pip install llama-cpp-python, then set MAX_AI_GGUF_PATH=/path/to/model.gguf

Every backend exposes answer(history) -> {"reply", "thinking", "sources", "card", ...}.
"""
import os

SYSTEM_PROMPT = (
    "You are Mad Max, developed by Pranov. You know a lot about computer science, give brief answers, "
    "talk naturally and can give code snippets for anything. You are a helpful assistant for coders."
)


class OllamaBackend:
    def __init__(self):
        import json
        import urllib.request

        self._model = os.environ.get("MAX_AI_OLLAMA_MODEL", "qwen2.5:3b")
        self._base_url = os.environ.get("MAX_AI_OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.name = f"Qwen 2.5 (Ollama)"

        # Verify the model is available in the local Ollama instance
        req = urllib.request.Request(f"{self._base_url}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        available = [m["name"] for m in data.get("models", [])]
        if self._model not in available:
            raise RuntimeError(
                f"Model '{self._model}' not found in Ollama. "
                f"Available: {available}. Run: ollama pull {self._model}"
            )

    def answer(self, history):
        import json
        import urllib.request

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": role, "content": text} for role, text in history]
        payload = json.dumps({"model": self._model, "messages": messages, "stream": False}).encode()
        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        reply = data.get("message", {}).get("content", "").strip()
        return {"reply": reply, "thinking": [], "sources": [], "card": None, "route": "model"}


class GGUFBackend:
    name = "Local GGUF model"

    def __init__(self):
        from llama_cpp import Llama  # optional dependency
        path = os.environ.get("MAX_AI_GGUF_PATH")
        if not path or not os.path.exists(path):
            raise FileNotFoundError("Set MAX_AI_GGUF_PATH to a downloaded .gguf model file")
        self.llm = Llama(model_path=path, n_ctx=int(os.environ.get("MAX_AI_GGUF_CTX", "4096")), verbose=False)

    def answer(self, history):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": role, "content": text} for role, text in history]
        out = self.llm.create_chat_completion(messages=messages, max_tokens=1024, temperature=0.6)
        reply = out["choices"][0]["message"]["content"].strip()
        return {"reply": reply, "thinking": [], "sources": [], "card": None, "route": "model"}


BACKENDS = {"ollama": OllamaBackend, "gguf": GGUFBackend}
_backend, _error = None, None


def get_backend():
    """Load the configured backend once. Returns (backend, None) or (None, error message)."""
    global _backend, _error
    if _backend is None and _error is None:
        choice = os.environ.get("MAX_AI_BACKEND", "ollama").lower()
        try:
            _backend = BACKENDS[choice]()
        except KeyError:
            _error = f"Unknown MAX_AI_BACKEND '{choice}'. Use one of: {', '.join(BACKENDS)}."
        except Exception as e:
            _error = f"{choice} backend is not ready: {e}"
    return _backend, _error
