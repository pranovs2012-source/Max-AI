"""Max AI database: stores chat history.

Set DATABASE_URL to a Postgres connection string for persistent storage, e.g.
    postgresql://user:password@host/dbname?sslmode=require

Without one, a local SQLite file is used.
"""
import os
import sqlite3
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
URL = next((os.environ[k] for k in ("DATABASE_URL", "POSTGRES_URL", "SUPABASE_DB_URL")
            if os.environ.get(k)), None)
SQLITE_PATH = os.environ.get("MAX_AI_DB") or os.path.join(HERE, "maxlog.db")
if os.environ.get("VERCEL") and not os.environ.get("MAX_AI_DB"):
    SQLITE_PATH = "/tmp/maxlog.db"

if URL:
    import psycopg
    KIND = "postgres"
else:
    KIND = "sqlite"


def _postgres_url(url):
    if "sslmode=" not in url and not any(h in url for h in ("@localhost", "@127.0.0.1", "@postgres:")):
        url += ("&" if "?" in url else "?") + "sslmode=require"
    return url


@contextmanager
def connect():
    if KIND == "postgres":
        conn = psycopg.connect(_postgres_url(URL), connect_timeout=10)
    else:
        conn = sqlite3.connect(SQLITE_PATH)
    try:
        yield _Conn(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class _Conn:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        if KIND == "postgres":
            sql = sql.replace("?", "%s")
            cur = self.conn.cursor()
            cur.execute(sql, params)
            return cur
        return self.conn.execute(sql, params)


def init():
    with connect() as db:
        if KIND == "postgres":
            db.execute("""CREATE TABLE IF NOT EXISTS chat_history (
                id BIGSERIAL PRIMARY KEY,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMPTZ DEFAULT now())""")
        else:
            db.execute("""CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")


def save_message(role, content):
    with connect() as db:
        db.execute("INSERT INTO chat_history (role, content) VALUES (?, ?)", (role, content))


def load_messages(limit=None):
    with connect() as db:
        if limit:
            rows = db.execute(
                "SELECT role, content FROM (SELECT id, role, content FROM chat_history "
                "ORDER BY id DESC LIMIT ?) recent ORDER BY id", (limit,)
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT role, content FROM chat_history ORDER BY id"
            ).fetchall()
    return [{"role": r, "content": c} for r, c in rows]


def clear_messages():
    with connect() as db:
        db.execute("DELETE FROM chat_history")
