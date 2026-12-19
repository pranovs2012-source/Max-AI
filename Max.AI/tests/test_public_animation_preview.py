"""The missing-secret public route is animation-only, not an auth bypass."""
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

    def test_home_and_preview_show_animation_only(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Enter Mad Max", home.data)
        self.assertIn(b'id="scene"', home.data)

        preview = self.client.get("/demo")
        self.assertEqual(preview.status_code, 200)
        self.assertIn(b"Animation preview", preview.data)
        self.assertNotIn(b"chat-messages", preview.data)

    def test_missing_secret_redirects_account_pages_and_blocks_chat(self):
        self.assertEqual(self.client.get("/login").status_code, 302)
        self.assertEqual(self.client.get("/dashboard").status_code, 302)
        response = self.client.post("/chat", json={"message": "hello"})
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"FLASK_SECRET_KEY", response.data)

    def test_preview_redirects_to_login_when_secret_is_configured(self):
        max_ai._missing_secret_key = False
        response = self.client.get("/demo")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)


if __name__ == "__main__":
    unittest.main()
