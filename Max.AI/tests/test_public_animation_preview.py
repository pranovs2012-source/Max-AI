"""The missing-secret public route uses only local Agentic chat, not account APIs."""
import importlib
import os
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

with patch.dict(os.environ, {"VERCEL": "1"}, clear=False):
    for key in ("FLASK_SECRET_KEY", "DATABASE_URL", "POSTGRES_URL", "SUPABASE_DB_URL", "MAX_AI_DB"):
        os.environ.pop(key, None)
    max_ai = importlib.import_module("MAX_AI")


class PublicAnimationPreviewTest(unittest.TestCase):
    def setUp(self):
        self.previous_state = (max_ai._missing_secret_key, max_ai._db_error, max_ai._db_checked)
        max_ai._missing_secret_key = True
        max_ai._db_error = "Database unavailable"
        max_ai._db_checked = time.time()
        max_ai.app.config["TESTING"] = True
        self.client = max_ai.app.test_client()

    def tearDown(self):
        (max_ai._missing_secret_key, max_ai._db_error, max_ai._db_checked) = self.previous_state

    def test_home_offers_local_agentic_demo(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Enter Agentic Mode", home.data)
        self.assertIn(b'id="scene"', home.data)

    def test_demo_uses_local_agentic_chat(self):
        response = self.client.get("/demo")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Public local demo", response.data)
        self.assertIn(b"chat-messages", response.data)
        self.assertIn(b'value="chat" disabled', response.data)
        self.assertIn(b'value="agentic" selected', response.data)
        self.assertIn(b'body class="jarvis-mode"', response.data)
        self.assertIn(b'id="jarvisOrb"', response.data)
        self.assertIn(b'id="jarvisMic"', response.data)
        self.assertIn(b"Hello, I'm Mad Max.", response.data)
        self.assertIn(b'id="jarvisChatBtn"', response.data)
        self.assertIn(b'id="jarvisTestOllama"', response.data)
        self.assertIn(b'aria-live="polite"', response.data)
        self.assertIn(b"const DEMO_MODE = true", response.data)

    def test_missing_secret_redirects_account_pages_and_blocks_chat(self):
        self.assertEqual(self.client.get("/login").status_code, 302)
        self.assertEqual(self.client.get("/dashboard").status_code, 302)
        response = self.client.post("/chat", json={"message": "hello"})
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"FLASK_SECRET_KEY", response.data)

    def test_demo_redirects_to_login_when_secret_is_configured(self):
        max_ai._missing_secret_key = False
        response = self.client.get("/demo")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)


if __name__ == "__main__":
    unittest.main()
