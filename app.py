"""Root Flask entrypoint for Vercel deployments using the repository as project root."""
from api.index import app  # noqa: F401
